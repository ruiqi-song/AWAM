"""Private action-equivalence and observation-information audits, never Planner feedback."""
from __future__ import annotations
import base64
import json
import re
from pathlib import Path
from typing import Any
import httpx
from openai import OpenAI, APIConnectionError, APITimeoutError, APIStatusError
from awam.planner.primitives import lane_modifier_fields


def _audit_client(config):
    return OpenAI(base_url=config.base_url, timeout=90, max_retries=config.request_retries,
                  http_client=httpx.Client(trust_env=False))


def _json_completion(client, config, messages, *, max_tokens, temperature=None):
    options = dict(model=config.model.split(':',1)[1], messages=messages,
        max_tokens=max_tokens, response_format={'type':'json_object'},
        reasoning_effort=config.reasoning_effort if config.enable_thinking else 'none',
        extra_body={'enable_thinking':config.enable_thinking,
                    'thinking':{'type':'enabled' if config.enable_thinking else 'disabled'}})
    if temperature is not None:
        options['temperature'] = temperature
    return client.chat.completions.create(**options)


POLICY = '''Judge whether two robot action descriptions request the SAME complete action.
The reference is not a preferred plan to imitate: compare only semantic equivalence.
Require identical active arms, Primitive types, physical object instances, destination
and spatial relation, and compatible modifiers (direction,
counts, giver/receiver, tool, effect and goals). Articles and synonymous phrases may
differ. Extra qualifiers are equivalent only if they identify the SAME instance and
relation, rather than narrowing/changing them. Use the labeled current Head, Left Wrist,
Right Wrist views to disambiguate identities. Never assume all same-category objects
are interchangeable, infer a transfer, allow a different arm/order/destination, or use
physical feasibility as equivalence. If the views/text do not establish identity, return
uncertain. Do not suggest actions or rewrite either description. Return JSON only:
{"verdict":"equivalent|different|uncertain","reason":"brief evidence"}.'''

def article_insensitive_actions_equal(predicted: dict, reference: dict) -> bool:
    """Offline comparison only; preserve all non-article action information."""
    def normalize(value):
        if isinstance(value, str):
            return ' '.join(re.sub(r'\b(?:a|an|the)\b', '', value,
                                   flags=re.IGNORECASE).split())
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return value
    p = {s: predicted[s] for s in ('left', 'right', 'dual_arm') if predicted.get(s)}
    r = {s: reference[s] for s in ('left', 'right', 'dual_arm') if reference.get(s)}
    return p != r and structural_guard(predicted, reference) is None and normalize(p) == normalize(r)

def structural_guard(predicted: dict, reference: dict) -> str | None:
    for side in ('left', 'right', 'dual_arm'):
        p, r = predicted.get(side), reference.get(side)
        if bool(p) != bool(r):
            return 'active arms differ'
        if not p:
            continue
        if p['primitive'] != r['primitive']:
            return 'Primitive types differ'
        pp, rp = lane_modifier_fields(p), lane_modifier_fields(r)
        for key in pp.keys() & rp.keys():
            if pp[key] != rp[key] or type(pp[key]) is not type(rp[key]):
                return f'explicit modifier differs: {key}'
    return None

class SemanticActionJudge:
    def __init__(self, config):
        self.config = config
        self.client = _audit_client(config)

    def __call__(self, predicted: dict, reference: dict, observation: dict,
                 frozen: Path) -> dict[str, Any]:
        reason = structural_guard(predicted, reference)
        if reason:
            return {'verdict':'different','reason':reason,'method':'structural_guard'}
        # Exact source arguments need no language-model interpretation, even
        # when the train-only runtime catalog lacks this held-out condition.
        p = {s:predicted[s] for s in ('left','right','dual_arm') if predicted.get(s)}
        r = {s:reference[s] for s in ('left','right','dual_arm') if reference.get(s)}
        if p == r:
            return {'verdict':'equivalent','reason':'identical source lane arguments',
                    'method':'source_argument_equality'}
        content = [{'type':'text','text':json.dumps({'prediction':p,'reference':r},ensure_ascii=False)}]
        for view in ('head','left_wrist','right_wrist'):
            content.append({'type':'text','text':view})
            data = base64.b64encode((frozen/observation['images'][view]).read_bytes()).decode()
            content.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+data}})
        try:
            response = _json_completion(self.client, self.config,
                [{'role':'system','content':POLICY},{'role':'user','content':content}],
                max_tokens=512, temperature=0)
            result = json.loads(response.choices[0].message.content)
            if result.get('verdict') not in {'equivalent','different','uncertain'} or not isinstance(result.get('reason'),str):
                raise ValueError('invalid semantic verdict')
            return {**result,'method':'multimodal_judge','model':self.config.model,
                    'usage':response.usage.model_dump() if response.usage else None}
        except Exception as exc:
            transport = isinstance(exc, (APIConnectionError, APITimeoutError))
            category = ('transport' if transport else 'provider_status' if isinstance(exc, APIStatusError)
                        else 'response_format' if isinstance(exc, (ValueError, TypeError, IndexError))
                        else 'internal')
            return {'verdict':'uncertain',
                    'reason':('semantic judge transport failed after configured retries' if transport
                              else 'semantic judge failed: ' + category),
                    'error_type':type(exc).__name__, 'failure_category':category,
                    'retryable':transport or (isinstance(exc, APIStatusError) and exc.status_code in {408,409,429,500,502,503,504}),
                    'transport_retry_budget':self.config.request_retries,
                    'method':'multimodal_judge'}

class ObservationInformationJudge:
    def __init__(self, config):
        self.config = config

    def __call__(self, episode, frozen, records, audits):
        reasons = []
        for audit in audits:
            if audit.get('assistant_reason'):
                reasons.append(audit['assistant_reason'])
            if any(c.get('name') == 'execute_primitive' for c in audit.get('accepted_tool_calls', [])):
                break
        frames = {0}
        for row in records:
            if row['decision']['tool'] != 'observe':
                break
            if row['advanced']:
                frames.update(range(row['frame']+28, row['frame']+row['recorded_rows']+1, 28))
        prompt = (
            'Evaluate information acquired before the first manipulation, independently of '
            'action timing, GT call counts and action correctness. Use only the ordered Head '
            'images actually available to the Planner and its Reason text below. For make_kong '
            'require discarded tile identity and corresponding matching tiles; for conveyor '
            'require first exemplar identity and identification of its later matching appearance; '
            'for imitate_sorting_sequence require the complete ordered demonstrated placements. '
            'For play_tic_tac_toe, before the first manipulation require identifying the '
            'controlled near-side two-arm robot and its O rings, the far-side opponent arm '
            'and X pieces, occupied board cells and whose turn it is. An empty initial board '
            'and the robot first turn do not require observing an opponent move first. '
            'Do not apply exemplar, tile identity or demonstration-order requirements to '
            'tic-tac-toe. This initial audit does not assess later opponent-turn observations. '
            'A claim that observation is finished is not evidence. Missing, ambiguous or '
            'occluded evidence means insufficient; contradicted identities/order mean incorrect. '
            'Return JSON {"verdict":"correct|incorrect|insufficient","reason":"specific evidence",'
            '"identified_information":"what the Reason actually establishes"}. Do not propose '
            'actions or fill in missing information for the Planner. This is a visual model '
            'audit, not simulator ground truth.\n'+json.dumps(
                {'task':episode['task'], 'instruction':episode['task_instruction'],
                 'reason_history':reasons}, ensure_ascii=False))
        content = [{'type':'text', 'text':prompt}]
        for frame in sorted(frames):
            path = frozen/episode['observations'][frame]['images']['head']
            content += [{'type':'text','text':f'Head frame {frame}'},
                        {'type':'image_url','image_url':{'url':'data:image/png;base64,'+
                         base64.b64encode(path.read_bytes()).decode()}}]
        try:
            client = _audit_client(self.config)
            response = _json_completion(client, self.config,
                [{'role':'user','content':content}], max_tokens=1024)
            answer = json.loads(response.choices[0].message.content)
            if answer.get('verdict') not in {'correct','incorrect','insufficient'}:
                raise ValueError('invalid information verdict')
            return {**answer, 'method':'observed_head_and_reason_model_audit',
                    'frames':sorted(frames), 'privileged_ground_truth':False}
        except Exception as exc:
            return {'verdict':'insufficient','reason':'information audit unavailable',
                    'error_type':type(exc).__name__, 'frames':sorted(frames)}
