"""Passive audit wrapper around the existing actor-only policy factory."""


class AuditedActorOnlyPolicy:
    def __init__(self,*args,actor_only_factory):
        self.delegate=actor_only_factory(*args)
        self.rows=[]

    def __call__(self,policy,observations,scenario):
        action=self.delegate(policy,observations,scenario)
        self.rows.append(dict(scenario_id=id(scenario),action=action.detach().cpu().numpy().copy()))
        return action
