"""Explicit job selection and passive root policy audit; no source mutation."""
from contextlib import contextmanager
from research.mission_no_dasr_reference_v1.policy import AuditedActorOnlyPolicy
from research.mission_external_reference_v1.design import specification


@contextmanager
def installed(parent,output,projection,job):
    pilot=parent.base.run_pilot
    old=(parent.HERE,parent.base.project_substep_jump,pilot.ResidualPolicyAction,pilot.run)
    policies=[];specs=[]
    delegate=old[2] if job['DASR_enabled'] else parent.base.ActorOnlyPolicy
    def factory(*args):
        wrapped=AuditedActorOnlyPolicy(*args,actor_only_factory=delegate)
        policies.append(wrapped)
        return wrapped
    def run(arm,template,primary,recovery,folder):
        actual=specification(template,job)
        specs.append(actual)
        return old[3](arm,actual,primary,recovery,folder)
    try:
        parent.HERE=output
        parent.base.project_substep_jump=projection
        pilot.ResidualPolicyAction=factory
        pilot.run=run
        yield policies,specs,delegate
    finally:
        parent.HERE,parent.base.project_substep_jump,pilot.ResidualPolicyAction,pilot.run=old
