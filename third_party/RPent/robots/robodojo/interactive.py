"""Restore native interactive reference scheduling on the CollectEnv bridge."""
from types import MethodType


def install_reference_schedule(env) -> bool:
    """Reuse native interpolation and control queues for task-owned ref actions."""
    if not getattr(env, 'interact', False):
        return False
    if not callable(getattr(env, 'query_support_arm_traj', None)):
        raise ValueError('Interactive RoboDojo task lacks its reference trajectory scheduler')
    from src.collect_client.collect_env import _expand_control_info

    def apply_target(self, control_info, env_idx=0):
        frames = _expand_control_info(self, control_info, env_idx)
        queue = self.support_arm_action[env_idx]
        for frame in frames:
            if queue:
                frame.update(queue.pop(0))
        self.robot_manager.control_manager.push([env_idx], [frames])
        while self.robot_manager.control_manager.get_empty([env_idx]) != [env_idx]:
            self.step([env_idx])
        self.reward_manager.step([env_idx])
        self.query_support_arm_traj(env_idx=env_idx)
        check = getattr(self, 'check_support_arm_stable', None)
        if check is not None:
            check(env_idx=env_idx)

    env.apply_target = MethodType(apply_target, env)
    return True


def private_robot_positions(env) -> dict:
    """Evaluator-only physical joints; never a Planner observation field."""
    manager = env.robot_manager
    return {robot.arm_name: {
        'type': robot.type,
        'joints': manager.get_joint(robot, env_idx_list=[0])[0].tolist(),
    } for robot in manager.robot_list}
