"""Execution-owned, demonstration-calibrated call limits for Pour and Twist.

Limits are priors over all published source episodes, not runtime GT cursors or
physical success measurements. Source intervals never enter model feedback.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import math
import json
from statistics import median
from typing import Any, Sequence


class PrimitiveCallBudget:
    def __init__(self, steps: Sequence[Any], execution_steps: int = 28) -> None:
        self.execution_steps = execution_steps
        self.limits: dict[str, int] = {}
        self.calibration: dict[str, dict] = {}
        self._current: str | None = None
        self._calls = 0
        self._lane_limits = {}
        self._lane_calls = {}
        for planned in steps:
            identity = getattr(planned, 'released_step_id', '')
            memory_condition = (identity.startswith('memory:') and
                                getattr(planned.step, 'benchmark', None) == 'robodojo')
            if not (identity.startswith('robodojo:') or memory_condition):
                continue
            lanes = [getattr(planned.step, side, None) for side in ('left', 'right')]
            if not any(lane and lane.get('primitive') in {'Pour', 'Twist'} for lane in lanes):
                continue
            grouped = defaultdict(set)
            for source in getattr(planned, 'source_provenance', ()):
                if not {'task', 'episode', 'interval'} <= source.keys():
                    continue
                grouped[(source['task'], source['episode'])].add(tuple(source['interval']))
            spans = []
            for intervals in grouped.values():
                merged: list[list[int]] = []
                for start, end in sorted(intervals):
                    if merged and start <= merged[-1][1] + 1:
                        merged[-1][1] = max(merged[-1][1], end)
                    else:
                        merged.append([start, end])
                spans.extend(end - start + 1 for start, end in merged)
            if memory_condition and not spans:
                raise ValueError('Memory Pour/Twist condition lacks source schedule intervals')
            if spans:
                self.limits[identity] = max(1, math.ceil(median(spans) / self.execution_steps))
                self.calibration[identity] = {
                    'instruction': planned.condition, 'source_runs': len(spans),
                    'median_rows': median(spans), 'call_limit': self.limits[identity]}

        # Scheduled lanes retain their budget when the peer arm changes work.
        for planned in steps:
            identity = getattr(planned, 'released_step_id', '')
            if identity in self.limits:
                for key in self._scheduled_lanes(planned):
                    self._lane_limits[key] = min(self._lane_limits.get(key, self.limits[identity]), self.limits[identity])

    @staticmethod
    def _lane(planned, side):
        lane = getattr(planned.step, side, None)
        if lane is None or isinstance(lane, Mapping):
            return lane
        if is_dataclass(lane):
            return asdict(lane)
        if hasattr(lane, 'model_dump'):
            return lane.model_dump(exclude_none=True)
        raise TypeError(f'unsupported Primitive lane: {type(lane).__name__}')

    @classmethod
    def _scheduled_lanes(cls, planned):
        if planned is None:
            return []
        return [(side, json.dumps(lane, sort_keys=True))
                for side in ('left', 'right')
                if (lane := cls._lane(planned, side))
                and lane.get('primitive') in {'Pour', 'Twist'}]

    def _lane_feedback(self, keys):
        states = [dict(completed_calls=self._lane_calls.get(key, 0),
                       call_limit=self._lane_limits[key],
                       reached=self._lane_calls.get(key, 0) >= self._lane_limits[key])
                  for key in keys if key in self._lane_limits]
        if not states:
            return {}
        # A completed lane must be removed before continuing a mixed call.
        return {'operation_budget': next((v for v in states if v['reached']), states[0])}

    def limit_for(self, planned, side: str) -> int | None:
        """Released per-lane limit, shared by runtime and private RL labels."""
        if side not in ('left', 'right'):
            raise ValueError('Explicit scheduled arm required')
        for key in self._scheduled_lanes(planned):
            if key[0] == side:
                return self._lane_limits.get(key)
        return None

    def _feedback(self, identity: str) -> dict:
        return {'operation_budget': {
            'completed_calls': self._calls,
            'call_limit': self.limits[identity],
            'reached': self._calls >= self.limits[identity],
        }}

    def before(self, identity: str, *, planned=None) -> dict | None:
        keys = self._scheduled_lanes(planned)
        lane_feedback = self._lane_feedback(keys)
        if lane_feedback and lane_feedback["operation_budget"]["reached"]:
            return {**lane_feedback, "error": "operation call budget reached for a requested arm/object operation; no action executed. Remove that completed scheduled operation and choose the next applicable operation. Schedule completion does not verify physical success."}
        if (identity in self.limits and identity == self._current
                and self._calls >= self.limits[identity]):
            return {**self._feedback(identity),
                    'error': 'operation call budget reached; no action executed. '
                             'Choose the next applicable operation; budget completion '
                             'does not verify the physical effect.'}
        return None

    def record(self, identity: str, *, rows: int, succeeded: bool, planned=None) -> dict:
        # Rejections, partial execution, Observe and posture tools do not count
        # or silently reopen an exhausted unchanged operation.
        if not succeeded or rows != self.execution_steps:
            return {}
        keys = self._scheduled_lanes(planned)
        if planned is not None:
            # Only an executed non-posture operation on the SAME arm starts
            # a new attempt. Peer work and Reset/Observe do not reopen it.
            for side in ('left', 'right'):
                lane = self._lane(planned, side)
                if lane and lane.get('primitive') not in {'Pour', 'Twist', 'Reset', 'Observe', 'inactive'}:
                    for key in list(self._lane_calls):
                        if key[0] == side:
                            del self._lane_calls[key]
            for key in keys:
                if key in self._lane_limits:
                    self._lane_calls[key] = self._lane_calls.get(key, 0) + 1
        if identity != self._current:
            self._current, self._calls = identity, 0
        self._calls += 1
        return self._lane_feedback(keys) or (self._feedback(identity) if identity in self.limits else {})
