"""Private recorded-action order matching and replay-boundary attribution."""
from __future__ import annotations
from awam.evaluation.model_audits import article_insensitive_actions_equal


class PrimitiveSequenceMatcher:
    """Allow current-phase repetitions or one next phase; never search ahead."""

    def __init__(self, phases: list[dict]):
        self.phases = []
        for phase in phases:
            # Posture return is a scene-dependent strategy, not a task event.
            if phase['tool'] == 'reset':
                continue
            phase = {**phase, 'arguments': {k: v for k, v in phase['arguments'].items()
                      if not (k in {'left', 'right'} and v.get('primitive') == 'Reset')}}
            if phase['tool'] == 'execute_primitive' and not phase['arguments']:
                continue
            # Consecutive identical complete calls describe one operation run.
            # Call/event counts and physical completion are not order evidence.
            if self.phases and self.phases[-1]['tool'] == phase['tool'] and self.phases[-1]['arguments'] == phase['arguments']:
                self.phases[-1]['interval'][1] = phase['interval'][1]
            else:
                self.phases.append({**phase, 'interval': list(phase['interval'])})
        if not self.phases:
            raise ValueError('sequence matching requires source operation phases')
        self.cursor = -1

    @property
    def complete(self):
        return self.cursor == len(self.phases) - 1

    def match(self, tool: str, arguments: dict) -> dict:
        task_arguments = {k: v for k, v in arguments.items()
                          if not (k in {'left', 'right'} and isinstance(v, dict) and v.get('primitive') == 'Reset')}
        reset_only = tool == 'execute_primitive' and bool(arguments) and not task_arguments
        if tool == 'reset' or reset_only:
            valid = reset_only or (set(arguments) <= {'arm'} and arguments.get('arm', 'both') in {'left', 'right', 'both'})
            return dict(matched=valid, phase_index=self.cursor, phase_count=len(self.phases),
                        transition='OPTIONAL_RESET', complete=self.complete,
                        evidence='Strategy posture return; no task-order progress or physical-success evidence')
        candidates = [0] if self.cursor < 0 else [self.cursor, self.cursor + 1]
        for index in candidates:
            if index >= len(self.phases):
                continue
            phase = self.phases[index]
            predicted = task_arguments
            equal = predicted == phase['arguments']
            if tool == 'execute_primitive' and phase['tool'] == tool and not equal:
                equal = article_insensitive_actions_equal(predicted, phase['arguments'])
            if phase['tool'] != tool or not equal:
                continue
            previous = self.cursor
            self.cursor = index
            return dict(matched=True, phase_index=index, phase_count=len(self.phases),
                        transition='REPEAT' if index == previous else 'NEXT',
                        source_interval=phase['interval'], complete=self.complete,
                        evidence='Primitive order only; no timing, event-count or physical-completion verification')
        return dict(matched=False, phase_index=self.cursor, phase_count=len(self.phases),
                    complete=self.complete, evidence='neither current nor next complete source operation matches')

def _lanes(action):
    return {side: action[side] for side in ('left','right','dual_arm') if action.get(side)}

def strike_window_conflict(records, segments, frame, prediction):
    """Explain a mismatch; never grant a match or expose labels to the Planner.

    Require a distinct, previously unrequested Strike target wholly played
    inside the preceding matched 28-row chunk. A repeated request for a Strike
    the Planner actually dispatched is not this replay attribution.
    """
    if not records:
        return None
    previous = records[-1]
    command = previous.get('decision') or {}
    actual, prior = _lanes(prediction), _lanes(command.get('arguments') or {})
    if (not previous.get('advanced') or previous.get('recorded_rows') != 28
            or previous.get('next_recorded_frame') != frame
            or command.get('tool') != 'execute_primitive'
            or len(actual) != 1 or actual.keys() != prior.keys()):
        return None
    side = next(iter(actual))
    p, q = actual[side], prior[side]
    if (p.get('primitive') != 'Strike' or q.get('primitive') != 'Strike'
            or p.get('object') == q.get('object')
            or {k:v for k,v in p.items() if k!='object'} !=
               {k:v for k,v in q.items() if k!='object'}):
        return None
    if any(r.get('advanced') and _lanes(r.get('decision',{}).get('arguments',{})) == actual
           for r in records):
        return None
    start = previous['frame']
    for segment in segments:
        lo, hi = segment['interval']
        if start < lo <= hi < frame and _lanes(segment.get('action') or {}) == actual:
            return {
                'code':'RECORDED_STRIKE_WINDOW_CROSSED_TARGET',
                'recorded_window':[start,frame],
                'crossed_target_interval':[lo,hi],
                'previous_request':prior,
                'crossed_source_action':actual,
                'claim':'Recorded replay played a complete different Strike target without '
                        'a Planner request for it. This does not prove the prediction correct '
                        'or physical task success; matching and advancement are unchanged.',
            }
    return None

def recorded_budget_conflict(records: list[dict]) -> dict | None:
    """Attribute a rejected continuation to conflicting fixed-budget replay.

    Private diagnosis only: never accepts a call, advances a frame, changes
    the budget or proves success. Requires the same budgeted operation to have
    just been accepted and its public execution budget still to be pending.
    """
    if len(records) < 2:
        return None
    previous, current = records[-2:]
    budget = previous.get('operation_budget') or {}
    predicted = current.get('decision', {}).get('arguments', {})
    kinds = {v.get('primitive') for k, v in predicted.items()
             if k in {'left','right','dual_arm'} and isinstance(v, dict)}
    if (current.get('status') != 'GT_MISMATCH' or current.get('advanced')
            or not previous.get('advanced') or kinds not in ({'Pour'}, {'Twist'})
            or not budget or budget.get('reached') is not False
            or current.get('instruction') != previous.get('instruction')
            or current.get('frame') != previous.get('next_recorded_frame')
            or current.get('reference', {}).get('instruction') == current.get('instruction')):
        return None
    return {'code':'RECORDED_OPERATION_BUDGET_CONFLICT',
            'pending_budget':dict(budget),
            'evidence':'fixed execution budget still pending while recorded GT has changed operation; no acceptance or physical-success claim'}
