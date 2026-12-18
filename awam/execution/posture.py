"""Backend-independent posture targets and current-composition recovery anchor."""
from copy import deepcopy
import numpy as np


def joint_vector(value):
    q = np.asarray(value, dtype=np.float32)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise ValueError('posture requires finite [L6,Lg,R6,Rg] targets')
    return q.copy()


def reset_target(current, episode_start, *, arm='both', gripper_open=1.0):
    if arm not in {'left','right','both'}:
        raise ValueError('reset arm must be left, right or both')
    target, home = joint_vector(current), joint_vector(episode_start)
    for side, start in (('left',0),('right',7)):
        if arm in (side,'both'):
            target[start:start+7] = home[start:start+7]
            target[start+6] = gripper_open
    return target


def clearance_reset_trajectory(current, home, current_xyz, home_xyz, solve_ik,
                               *, arm='both', steps=28, lift_m=0.05, lift_arms=None):
    """Lift vertically before opening, then return home within one Reset prefix.

    Only selected arms change. Vertical IK preserves the current TCP orientation;
    unavailable geometry or IK rejects the whole trajectory before dispatch.
    This is a posture path, not an object-state check or collision certificate.
    """
    start = joint_vector(current)
    target = reset_target(start, home, arm=arm)
    if type(steps) is not int or steps < 8 or not np.isfinite(lift_m) or lift_m <= 0:
        raise ValueError('clearance reset requires at least8 steps and positive lift')
    lift_steps, open_steps = steps // 3, max(1, steps // 7)
    home_steps = steps - lift_steps - open_steps
    rows = np.repeat(start[None, :], steps, axis=0)
    for side, offset in (('left', 0), ('right', 7)):
        if arm not in (side, 'both'):
            continue
        selected = slice(offset, offset + 7)
        if lift_arms is not None and side not in lift_arms:
            rows[:, selected] = np.linspace(start[selected], target[selected], steps + 1)[1:]
            continue
        at_home = np.max(np.abs(start[offset:offset + 6] - target[offset:offset + 6])) <= 0.02
        if at_home and abs(float(start[offset + 6] - target[offset + 6])) <= 1e-5:
            continue
        if at_home:
            rows[:, selected] = np.linspace(start[selected], target[selected], steps + 1)[1:]
            continue
        xyz = np.asarray(current_xyz.get(side), dtype=float)
        origin = np.asarray(home_xyz.get(side), dtype=float)
        if (xyz.shape != (3,) or origin.shape != (3,)
                or not np.isfinite(xyz).all() or not np.isfinite(origin).all()):
            raise ValueError(f'{side}: reset requires current and home TCP positions')
        raised = xyz.copy()
        raised[2] = xyz[2] + lift_m
        previous_q = start[offset:offset + 6].copy()
        index = 0
        for point in np.linspace(xyz, raised, lift_steps + 1)[1:]:
            q = np.asarray(solve_ik(side, point.tolist()), dtype=float)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise ValueError(f'{side}: clearance IK requires finite6 joints')
            if np.max(np.abs(q - previous_q)) > 0.5:
                raise ValueError(f'{side}: discontinuous vertical clearance IK at {point.tolist()}')
            rows[index, offset:offset + 6] = q
            rows[index, offset + 6] = start[offset + 6]
            previous_q = q
            index += 1
        for aperture in np.linspace(start[offset + 6], 1., open_steps + 1)[1:]:
            rows[index, offset:offset + 6] = previous_q
            rows[index, offset + 6] = aperture
            index += 1
        last = rows[index - 1, selected].copy()
        rows[index:, selected] = np.linspace(last, target[selected], home_steps + 1)[1:]
    return rows


def posture_reached(current, target, *, joint_tolerance=1e-4, gripper_tolerance=1e-5):
    """Compare actual native joint state and gripper slots to a target.

    A command-valued gripper slot retains that meaning; this does not infer
    physical aperture, possession, or contact from it.
    """
    if joint_tolerance < 0 or gripper_tolerance < 0:
        raise ValueError('posture tolerances must be nonnegative')
    tolerance = np.full(14, joint_tolerance)
    tolerance[[6, 13]] = gripper_tolerance
    return bool(np.all(np.abs(joint_vector(current) - joint_vector(target)) <= tolerance))


class PrimitiveRecoveryAnchor:
    def __init__(self):
        self.composition = None
        self.targets = None

    def begin(self, composition, targets):
        if composition != self.composition:
            self.composition = deepcopy(composition)
            self.targets = joint_vector(targets)

    def clear(self):
        self.composition = self.targets = None

    def target(self):
        if self.targets is None:
            raise ValueError('current Primitive initial posture unavailable; no action executed')
        return self.targets.copy()
