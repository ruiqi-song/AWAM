"""Official XPolicyLab model interface, delegated to the owned AWAM policy."""

from awam.adapters.robodojo.policy import RoboDojoAWAMPolicy
from XPolicyLab.model_template import ModelTemplate


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.policy = RoboDojoAWAMPolicy(model_cfg)

    def bind_task(self, payload):
        return self.policy.bind_task(payload)

    def reset(self):
        return self.policy.reset()

    def update_obs(self, obs):
        return self.policy.update_obs(obs)

    def get_action(self):
        return self.policy.get_action()

    def get_action_with_audit(self):
        actions = self.policy.get_action()
        return {"actions": actions, "context": self.policy.audit_context()}

    def finish(self, payload):
        return self.policy.finish(payload)
