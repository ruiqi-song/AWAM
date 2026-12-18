"""Explicit provider-side history projection; RPent's stored history is untouched."""
from dataclasses import replace
import hashlib
import json

from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ThinkingPart, ToolCallPart, ToolReturnPart, RetryPromptPart

ROBOT_TOOLS = frozenset({'execute_primitive', 'recover', 'reset', 'observe'})
OMIT_ROBOT_REASONS = 'omit_completed_robot_reasons'
KEEP_LATEST_REASON = 'keep_latest_robot_reason'
KEEP_INITIAL_PLAN = 'omit_completed_robot_reasons_keep_initial_plan'
KEEP_ROBOT_REASONS = 'keep_completed_robot_reasons'
PRIOR_REASON_POLICIES = (KEEP_LATEST_REASON, KEEP_ROBOT_REASONS, 'keep', 'omit_completed_robot_reasons', KEEP_INITIAL_PLAN)


def project_prior_robot_reasons(messages, *, policy='keep', initial_plan_call_ids=None):
    """Omit only prose paired with robot calls that have a later matching return.

    Action arguments except reason, tool results, images, Memory reads and unmatched responses remain exact.
    This suppresses prior interpretations, not measured observations or actions.
    """
    if policy not in PRIOR_REASON_POLICIES:
        raise ValueError(f'unknown prior reason policy: {policy}')
    audit = {'policy': policy, 'removed_text_parts': 0, 'removed_text_chars': 0,
             'removed': [], 'removed_thinking_parts': 0, 'removed_thinking_chars': 0}
    if policy == 'keep':
        return messages, audit
    preserve = set(initial_plan_call_ids or ())
    if policy == KEEP_INITIAL_PLAN and initial_plan_call_ids is None:
        for message in messages:
            if isinstance(message, ModelResponse):
                calls = [p for p in message.parts if isinstance(p, ToolCallPart)
                         and p.tool_name in ROBOT_TOOLS]
                if calls:
                    preserve = {p.tool_call_id for p in calls}
                    break
    if policy == KEEP_LATEST_REASON:
        candidates = _completed_reason_candidates(messages)
        preserve = {p.tool_call_id for p in candidates[0][1]} if candidates else set()
    audit['initial_plan_call_ids'] = sorted(preserve)
    returned = set()
    projected = list(messages)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ModelRequest):
            returned.update((p.tool_call_id, p.tool_name) for p in message.parts
                            if isinstance(p, (ToolReturnPart, RetryPromptPart))
                            and p.tool_name in ROBOT_TOOLS and p.tool_call_id)
        elif isinstance(message, ModelResponse):
            calls = [p for p in message.parts if isinstance(p, ToolCallPart)]
            if not calls or not all(p.tool_name in ROBOT_TOOLS and
                                    (p.tool_call_id, p.tool_name) in returned for p in calls):
                continue
            keep_plan = policy == KEEP_ROBOT_REASONS or (policy in (KEEP_INITIAL_PLAN, KEEP_LATEST_REASON) and any(p.tool_call_id in preserve for p in calls))
            texts = [] if keep_plan else [p for p in message.parts if isinstance(p, TextPart)]
            thoughts = [p for p in message.parts if isinstance(p, ThinkingPart) and p.content]
            reason_calls = [p for p in calls if p.tool_name == 'execute_primitive' and p.args_as_dict().get('reason')]
            if not keep_plan and reason_calls:
                projected[index] = replace(message, parts=[
                    replace(p, args={key: value for key, value in p.args_as_dict().items() if key != 'reason'})
                    if p in reason_calls else p for p in message.parts])
                message = projected[index]
                for call in reason_calls:
                    audit['removed_text_chars'] += len(str(call.args_as_dict()['reason']))
                    audit['removed_text_parts'] += 1
                    audit['removed'].append({'message_index': index, 'part_kind': 'tool_argument_reason',
                        'tool_call_ids': [call.tool_call_id],
                        'sha256': hashlib.sha256(str(call.args_as_dict()['reason']).encode()).hexdigest()})
            if not texts and not thoughts:
                continue
            # Keep an empty provider thinking part: DeepSeek's tool continuation
            # requires its field, but previous private reasoning must not re-enter.
            projected[index] = replace(message, parts=[
                replace(p, content='') if isinstance(p, ThinkingPart) else p
                for p in message.parts if keep_plan or not isinstance(p, TextPart)])
            for part in texts:
                audit['removed_text_parts'] += 1
                audit['removed_text_chars'] += len(part.content)
                audit['removed'].append({'message_index': index,
                    'tool_call_ids': [p.tool_call_id for p in calls],
                    'sha256': hashlib.sha256(part.content.encode()).hexdigest()})
            for part in thoughts:
                audit['removed_thinking_parts'] += 1
                audit['removed_thinking_chars'] += len(part.content)
                audit['removed'].append({'message_index': index, 'part_kind': 'thinking',
                    'tool_call_ids': [p.tool_call_id for p in calls],
                    'sha256': hashlib.sha256(part.content.encode()).hexdigest()})
    changed = audit['removed_text_parts'] or audit['removed_thinking_parts']
    return (projected if changed else messages), audit



def _completed_reason_candidates(messages):
    """Newest nonempty public reasons whose robot calls have actual later returns."""
    returned = set()
    candidates = []
    for message in reversed(messages):
        if isinstance(message, ModelRequest):
            returned.update((p.tool_call_id, p.tool_name) for p in message.parts
                            if isinstance(p, ToolReturnPart) and p.tool_name in ROBOT_TOOLS)
        elif isinstance(message, ModelResponse):
            calls = [p for p in message.parts if isinstance(p, ToolCallPart)]
            text = '\n'.join(str(p.args_as_dict().get('reason') or '').strip() for p in calls
                             if p.tool_name == 'execute_primitive' and p.args_as_dict().get('reason')
                             and p.args_as_dict()['reason'] != '[prior reason omitted]') or '\n'.join(
                p.content.strip() for p in message.parts if isinstance(p, TextPart) and p.content.strip())
            if text and calls and all(p.tool_name in ROBOT_TOOLS and
                                      (p.tool_call_id, p.tool_name) in returned for p in calls):
                candidates.append((message, calls, text))
    return candidates


class RobotReasonHistory:
    """One stateful projection for API, local models and real deployment."""
    def __init__(self):
        self.initial = None
        self.latest = None
        self._completed_order = {}
        self._calls = {}
        self._evidence = {}

    @staticmethod
    def _historical_evidence(call, returned):
        """Retain external-event samples and ended schedules, never assistant prose."""
        try:
            args = call.args_as_dict()
        except (ValueError, TypeError):
            return False
        observe = call.tool_name == 'observe' or (
            call.tool_name == 'execute_primitive' and
            all(isinstance(args.get(side), dict) and
                args[side].get('primitive') == 'Observe' for side in ('left', 'right')))
        if observe:
            return True
        content = returned.content
        values = content if isinstance(content, list) else [content]
        for value in values:
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    continue
            if isinstance(value, dict):
                log = value.get('log')
                result = log.get('result', value) if isinstance(log, dict) else value
                if isinstance(result, dict) and result.get('operation_schedule_complete') is True:
                    return True
        return False

    def _retain_evidence(self, messages):
        for message in messages:
            if isinstance(message, ModelResponse):
                for call in message.parts:
                    if isinstance(call, ToolCallPart) and call.tool_name in ROBOT_TOOLS:
                        self._calls[call.tool_call_id] = call
            elif isinstance(message, ModelRequest):
                for returned in message.parts:
                    if not isinstance(returned, ToolReturnPart):
                        continue
                    call = self._calls.get(returned.tool_call_id)
                    if call and call.tool_name == returned.tool_name and self._historical_evidence(call, returned):
                        self._evidence.setdefault(returned.tool_call_id, (call, returned))
        present = {part.tool_call_id for message in messages for part in message.parts
                   if isinstance(part, (ToolCallPart, ToolReturnPart))}
        missing = [(call, returned) for identity, (call, returned) in self._evidence.items()
                   if identity not in present]
        if not missing:
            return messages, []
        # Restore exact completed call/return pairs, in their original chronology.
        # No inferred event labels, new frames or assistant reasons are inserted.
        first = next((i for i, m in enumerate(messages) if isinstance(m, ModelRequest)), None)
        if first is None:
            return messages, []
        pairs = [message for call, returned in missing for message in (
            ModelResponse(parts=[call]), ModelRequest(parts=[returned]))]
        return [*messages[:first + 1], *pairs, *messages[first + 1:]], [c.tool_call_id for c, _ in missing]

    def project(self, messages, *, policy=KEEP_INITIAL_PLAN):
        if policy == KEEP_LATEST_REASON:
            from pydantic_ai.messages import UserPromptPart
            prefix = 'Latest task summary ('
            for message in messages:
                if isinstance(message, ModelRequest):
                    for part in message.parts:
                        if isinstance(part, ToolReturnPart) and part.tool_name in ROBOT_TOOLS:
                            key = (part.tool_call_id, part.tool_name)
                            if key not in self._completed_order:
                                self._completed_order[key] = len(self._completed_order) + 1
            candidates = _completed_reason_candidates(messages)
            if candidates:
                message, calls, text = candidates[0]
                position = max(self._completed_order[(p.tool_call_id, p.tool_name)] for p in calls)
                if self.latest is None or position >= self.latest[2]:
                    self.latest = (tuple(p.tool_call_id for p in calls), text, position,
                                   message.timestamp.isoformat())
            # Remove a prior injected snapshot if a caller supplies projected history.
            # RPent's stored original history and its ToolResults stay untouched.
            cleaned = [replace(m, parts=[p for p in m.parts if not (
                isinstance(p, UserPromptPart) and isinstance(p.content, str) and p.content.startswith(prefix))])
                if isinstance(m, ModelRequest) else m for m in messages]
            submitted, evidence = self._retain_evidence(cleaned)
            submitted, audit = project_prior_robot_reasons(submitted, policy=OMIT_ROBOT_REASONS)
            ids, text, position, timestamp = self.latest or ((), '', 0, '')
            present = any(isinstance(m, ModelResponse) and any(isinstance(p, ToolCallPart) and
                          p.tool_call_id in ids for p in m.parts) for m in messages)
            later = max(0, len(self._completed_order) - position)
            if text:
                snapshot = (f'{prefix}before robot action #{position}; response time {timestamp}; '
                            f'{later} later robot calls completed):\n{text}\n'
                            'Prior interpretation: update against subsequent actual tool results and current observations.')
                submitted = list(submitted)
                if submitted and isinstance(submitted[-1], ModelRequest):
                    submitted[-1] = replace(submitted[-1], parts=[*submitted[-1].parts, UserPromptPart(snapshot)])
                else:
                    submitted.append(ModelRequest(parts=[UserPromptPart(snapshot)]))
            audit.update(policy=policy, initial_plan_call_ids=[], initial_plan_retained_after_compaction=False,
                         latest_reason_call_ids=list(ids), latest_reason_retained_after_compaction=bool(text and not present),
                         latest_reason_action_position=position, latest_reason_later_completed_calls=later,
                         latest_reason_timestamp=timestamp,
                         retained_evidence_call_ids_after_compaction=evidence)
            return submitted, audit
        if policy == OMIT_ROBOT_REASONS:
            submitted, retained_evidence = self._retain_evidence(messages)
            submitted, audit = project_prior_robot_reasons(submitted, policy=policy)
            audit.update(initial_plan_call_ids=[], initial_plan_retained_after_compaction=False,
                         latest_reason_call_ids=[], latest_reason_retained_after_compaction=False,
                         retained_evidence_call_ids_after_compaction=retained_evidence)
            return submitted, audit
        from pydantic_ai.messages import SystemPromptPart
        if self.initial is None:
            for message in messages:
                if isinstance(message, ModelResponse):
                    calls = [p for p in message.parts if isinstance(p, ToolCallPart) and p.tool_name in ROBOT_TOOLS]
                    if calls:
                        self.initial = (tuple(p.tool_call_id for p in calls), '\n'.join(p.content for p in message.parts if isinstance(p, TextPart)))
                        break
        ids, plan = self.initial or ((), '')
        present = any(isinstance(m, ModelResponse) and any(isinstance(p, ToolCallPart) and p.tool_call_id in ids for p in m.parts) for m in messages)
        submitted = messages
        retained = False
        if plan and not present:
            submitted = list(messages)
            for index, message in enumerate(submitted):
                if isinstance(message, ModelRequest):
                    reminder = SystemPromptPart('Initial episode plan retained from the first action response (original intent, not current-state evidence):\n' + plan)
                    submitted[index] = replace(message, parts=[*message.parts, reminder])
                    retained = True
                    break
        submitted, retained_evidence = self._retain_evidence(submitted)
        submitted, audit = project_prior_robot_reasons(
            submitted, policy=policy, initial_plan_call_ids=ids)
        audit['initial_plan_call_ids'] = list(ids)
        audit['latest_reason_call_ids'] = []
        audit['latest_reason_retained_after_compaction'] = False
        audit['retained_evidence_call_ids_after_compaction'] = retained_evidence
        audit['initial_plan_retained_after_compaction'] = retained
        return submitted, audit


class BoundedEpisodeEvidence:
    """Opt-in raw evidence projection; not a progress ledger or success detector.

    A run groups consecutive identical manipulation arguments, excluding reason.
    Its latest returned sample says nothing about Primitive completion. The first
    two runs and last four runs retain source bindings and recent transitions;
    the initial successful view is separate. No production default enables this.
    """
    def __init__(self, *, prefix_runs=2, recent_runs=4):
        from collections import deque
        if type(prefix_runs) is not int or type(recent_runs) is not int or prefix_runs < 0 or recent_runs < 1:
            raise ValueError('evidence run bounds require prefix >= 0 and recent >= 1')
        self.prefix_limit = prefix_runs
        self._prefix = []
        self._recent = deque(maxlen=recent_runs)
        self._initial = None
        self._current = None
        self._last_step = -1

    @staticmethod
    def _payload(returned):
        values = returned.content if isinstance(returned.content, list) else [returned.content]
        for value in values:
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    continue
            if isinstance(value, dict) and type(value.get('step')) is int and not value.get('error'):
                return value
        return None

    @staticmethod
    def _sample(response, call, request, returned, step):
        from copy import deepcopy
        # Match the existing reason projection: actual arguments, not old claims.
        clean = replace(call, args={k: v for k, v in call.args_as_dict().items() if k != 'reason'})
        return {'step': step, 'identity': call.tool_call_id,
                'pair': (deepcopy(replace(response, parts=[clean])),
                         deepcopy(replace(request, parts=[returned])))}

    def observe(self, messages):
        calls = {}
        for message in messages:
            if isinstance(message, ModelResponse):
                for call in message.parts:
                    if isinstance(call, ToolCallPart):
                        calls[call.tool_call_id] = (message, call)
            elif isinstance(message, ModelRequest):
                for returned in message.parts:
                    if not isinstance(returned, ToolReturnPart):
                        continue
                    found = calls.get(returned.tool_call_id)
                    if not found or found[1].tool_name != returned.tool_name:
                        continue
                    response, call = found
                    payload = self._payload(returned)
                    if payload is None:
                        continue
                    step = payload['step']
                    if call.tool_name == 'view_env_state':
                        if step == 0 and self._initial is None:
                            self._initial = self._sample(response, call, message, returned, step)
                        continue
                    if call.tool_name != 'execute_primitive' or step <= self._last_step:
                        continue
                    self._last_step = step
                    try:
                        args = call.args_as_dict()
                    except (ValueError, TypeError):
                        continue
                    lanes = [args[s] for s in ('left', 'right', 'dual_arm')
                             if isinstance(args.get(s), dict)]
                    if not lanes or all(lane.get('primitive') in {'Reset', 'Recover', 'Observe', 'inactive'}
                                        for lane in lanes):
                        self._current = None
                        continue
                    signature = json.dumps({k: v for k, v in args.items() if k != 'reason' and v is not None}, sort_keys=True)
                    sample = self._sample(response, call, message, returned, step)
                    if self._current is not None and self._current['signature'] == signature:
                        self._current['sample'] = sample
                    else:
                        run = {'signature': signature, 'sample': sample}
                        self._current = run
                        if len(self._prefix) < self.prefix_limit:
                            self._prefix.append(run)
                        self._recent.append(run)

    def samples(self):
        records = ([self._initial] if self._initial else [])
        records += [run['sample'] for run in [*self._prefix, *self._recent]]
        unique = {record['identity']: record for record in records}
        return sorted(unique.values(), key=lambda record: record['step'])

    def project(self, messages):
        """Merge missing pairs without future evidence or broken tool pairing."""
        from copy import deepcopy
        present = {part.tool_call_id for message in messages for part in message.parts
                   if isinstance(part, (ToolCallPart, ToolReturnPart))}
        steps = {}
        for message in messages:
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    payload = self._payload(part)
                    if payload is not None:
                        steps[part.tool_call_id] = payload['step']
        if not steps:
            return messages, []
        current_step = max(steps.values())
        missing = [sample for sample in self.samples()
                   if sample['identity'] not in present and sample['step'] <= current_step]
        if not missing:
            return messages, []
        first = next((i for i, message in enumerate(messages) if isinstance(message, ModelRequest)), None)
        if first is None:
            return messages, []
        output = list(messages[:first + 1])
        pending = list(missing)
        for message in messages[first + 1:]:
            # A call/return is atomic. Add evidence before the next later call,
            # never between an existing call and its matching result.
            if isinstance(message, ModelResponse):
                later_steps = [steps[part.tool_call_id] for part in message.parts
                               if isinstance(part, ToolCallPart) and part.tool_call_id in steps]
                if later_steps:
                    while pending and pending[0]['step'] < min(later_steps):
                        output.extend(deepcopy(pending.pop(0)['pair']))
            output.append(message)
        # If no later native pair exists, keep existing pairing valid. Original
        # timestamps/step fields still identify these as historical samples.
        for sample in pending:
            output.extend(deepcopy(sample['pair']))
        return output, [sample['identity'] for sample in missing]
