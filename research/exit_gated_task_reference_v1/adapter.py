"""Public task/context addition, no actuator truth or repaired observer."""
import json
import numpy as np
import torch
from research.mppi_transfer_reference_v1.adapter import CalibratedProposal as Original
from research.mppi_transfer_reference_v1.common import selected_config
from research.exit_gated_task_reference_v1.controller import Controller
from research.exit_gated_task_reference_v1.gate import exit_gate,EXIT_THRESHOLD

ARM=None


class TaskContext:
    def __init__(self,owner,delegate):
        self.owner,self.delegate=owner,delegate

    def __getattr__(self,name):
        return getattr(self.delegate,name)

    def command(self,context):
        sc=self.owner.scenario
        command=sc._current_task_command().detach().clone()
        template=sc._weighted_local_slots(command,torch.ones(len(command),device=command.device)).detach().numpy().copy()
        gate,rear=exit_gate(context)
        loss=np.full(len(command),self.owner.deadzone,dtype=np.float32)
        self.owner.task_rows.append(dict(stage=sc.stage.detach().numpy().copy(),task_template=template,
            task_gate=gate.copy(),rear_longitudinal=rear.copy(),task_deadzone=loss.copy()))
        result=self.delegate.command(dict(context,task_template=template,task_gate=gate,task_deadzone=loss))
        if self.owner.calls%25==0:
            print(json.dumps(dict(arm=ARM,root_frame=self.owner.calls,gate_open=int(gate.sum()))),flush=True)
        return result


class Proposal(Original):
    def __init__(self,scenario,delegate,enabled,world):
        super().__init__(scenario,delegate,False,world)
        assert enabled and ARM in ('gated_hinge','gated_exact')
        assert all(abs(float(a.shape.radius)-.07)<1e-12 for a in world.agents)
        self.enabled=True
        self.deadzone=float(ARM=='gated_hinge')
        self.task_rows=[]
        self.controller=TaskContext(self,Controller(self.E,selected_config(),known_healthy=False))
