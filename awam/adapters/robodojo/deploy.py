"""Policy-only adapter; RoboDojo owns all reset, stepping and evaluation."""


def eval_one_episode(TASK_ENV, model_client):
    binding = {"task": TASK_ENV.task_name}
    if hasattr(TASK_ENV, "env_seeds"):
        binding["layout"] = int(TASK_ENV.env_seeds[0])
    if hasattr(TASK_ENV, "run_id"):
        binding["evaluation_id"] = str(TASK_ENV.run_id)
    model_client.call(func_name="bind_task", obs=binding)
    model_client.call(func_name="reset")
    import os

    audit = None
    if os.environ.get("AWAM_GT_AUDIT_ROOT"):
        from awam.adapters.robodojo.gt_audit import GroundTruthBridge

        audit = GroundTruthBridge(TASK_ENV, os.environ["AWAM_GT_AUDIT_ROOT"])
    completed = False
    try:
        # Same observation/action loop as the official demo_policy.
        while not TASK_ENV.is_episode_end():
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
            if audit is None:
                actions = model_client.call(func_name="get_action")
                audit_context = None
            else:
                delivery = model_client.call(func_name="get_action_with_audit")
                actions, audit_context = delivery["actions"], delivery["context"]
            for index, action in enumerate(actions):
                if audit is not None:
                    audit.before_action(audit_context, action)
                TASK_ENV.take_action(action)
                if audit is not None:
                    audit.after_action()
                if TASK_ENV.is_episode_end() or index + 1 == len(actions):
                    break
                model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        completed = True
    finally:
        if audit is not None:
            audit.close()
        # Lifecycle acknowledgment only; no reward, score or success enters AWAM.
        # Do not mask an original evaluator/transport exception with another RPC.
        if completed:
            model_client.call(func_name="finish", obs={"final_obs": TASK_ENV.get_obs()})


def eval_one_episode_batch(*args, **kwargs):
    raise NotImplementedError("AWAM policy declares eval_batch=false")
