"""Bounded summaries of observed TCP motion, independent of tasks and labels."""
from __future__ import annotations
import math


def tcp_sample(step, state):
    """Read Cartesian state only; commands and private object facts are ignored."""
    arms = {}
    for side in ('left', 'right'):
        pose = state.get(f'{side}_ee_pose')
        if pose is not None and len(pose) >= 3:
            xyz = [float(x) for x in pose[:3]]
            if all(math.isfinite(x) for x in xyz):
                arms[side] = xyz
    return {'step': int(step), 'tcp_xyz_m': arms}


class TcpMotionTrace:
    """Track hysteretic z reversals continuously across chunk boundaries.

    Turning points are motion evidence, never inferred contact/task events.
    Only the compact result crosses the Planner boundary, not raw samples.
    """
    def __init__(self, threshold_m=0.005):
        self.threshold = threshold_m
        self.tracks = {}

    def clear(self):
        self.tracks.clear()

    def summarize(self, samples):
        if len(samples) < 2:
            return None
        start, end = samples[0]['step'], samples[-1]['step']
        result = {}
        for side in ('left', 'right'):
            path = [(s['step'], s['tcp_xyz_m'].get(side)) for s in samples]
            # Missing samples break temporal continuity rather than bridging gaps.
            if any(xyz is None or len(xyz) != 3 or
                   not all(math.isfinite(v) for v in xyz) for _, xyz in path):
                self.tracks.pop(side, None)
                continue
            previous = self.tracks.get(side)
            if previous is None or previous['last'] != path[0]:
                previous = {'last': path[0], 'extreme': path[0], 'direction': 0}
            turns = []
            for point in path[1:]:
                frame, xyz = point
                extreme = previous['extreme']
                dz = xyz[2] - extreme[1][2]
                direction = previous['direction']
                if direction == 0:
                    if abs(dz) >= self.threshold:
                        previous['direction'] = 1 if dz > 0 else -1
                        previous['extreme'] = point
                elif direction * dz >= 0:
                    previous['extreme'] = point
                elif abs(dz) >= self.threshold:
                    turns.append({'step': extreme[0],
                                  'kind': 'z_peak' if direction > 0 else 'z_trough',
                                  'xyz_m': [round(v, 5) for v in extreme[1]]})
                    previous['direction'] = -direction
                    previous['extreme'] = point
                previous['last'] = point
            self.tracks[side] = previous
            length = sum(math.dist(a[1], b[1]) for a,b in zip(path,path[1:]))
            if length < 0.001:
                continue
            result[side] = {
                'start_xyz_m': [round(v,5) for v in path[0][1]],
                'end_xyz_m': [round(v,5) for v in path[-1][1]],
                'path_length_m': round(length,5),
                'z_range_m': [round(min(xyz[2] for _,xyz in path),5),
                              round(max(xyz[2] for _,xyz in path),5)],
                'vertical_turns': turns[-6:],
                'vertical_turn_count': len(turns),
                'earlier_turns_omitted': max(0, len(turns)-6),
            }
        if not result:
            return None
        return {'step_range': [start,end], 'sample_count':len(samples),
                'z_reversal_threshold_m':self.threshold,
                'meaning':'Observed TCP motion, not contact events or Primitive completion. '
                          'A turn may be confirmed in the following chunk.',
                'arms':result}


def tcp_height_trace(samples, arms, *, max_steps=28):
    """Expose observed per-step heights for Press lanes, including static paths.

    The first sample is the pre-action anchor; z_m contains subsequent actual
    control-step samples. No command, contact label or task counter is inferred.
    Missing/gapped or overlong paths are unavailable, never padded or truncated.
    """
    if not 2 <= len(samples) <= max_steps + 1:
        return None
    steps = [sample.get('step') for sample in samples]
    if any(type(step) is not int for step in steps) or any(b != a + 1 for a, b in zip(steps, steps[1:])):
        return None
    result = {}
    for side in arms:
        if side not in ('left', 'right'):
            continue
        try:
            heights = [float(sample['tcp_xyz_m'][side][2]) for sample in samples]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if not all(math.isfinite(z) for z in heights):
            continue
        result[side] = {'before_z_m': round(heights[0], 6),
                        'z_m': [round(z, 6) for z in heights[1:]],
                        'z_range_m': [round(min(heights), 6), round(max(heights), 6)]}
    if not result:
        return None
    return {'source': 'observed_tcp', 'step_range': [steps[0], steps[-1]],
            'observed_steps': len(samples) - 1, 'arms': result}
