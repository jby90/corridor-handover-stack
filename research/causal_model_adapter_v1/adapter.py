"""Controller proxy: only the predecision model context is repaired."""
import numpy as np
import torch

from research.causal_model_adapter_v1.engine import CausalEngine, forwarded_context
from research.mppi_execution_reference_v1.adapter import MppiProposal
from research.gradient_mpc_reference_v1.controller import Controller
from research.mppi_transfer_reference_v1.common import selected_config

EPISODES = [0, 8, 16, 24, 32, 40]


class PrefixComplete(BaseException):
    pass


class ControllerProxy:
    def __init__(self, owner, controller, episodes):
        self.owner, self.delegate, self.episodes = owner, controller, episodes
        self.engine = CausalEngine()
        self.contexts = []

    def __getattr__(self, key):
        return getattr(self.delegate, key)

    def command(self, context):
        owner = self.owner
        repair = self.engine.prepare(context, owner.records[-1]['final'] if owner.records else None,
                                     owner.previous_free)
        actual = forwarded_context(context, repair, self.episodes)
        if not owner.records:
            assert all(actual[k].dtype == context[k].dtype and
                       actual[k].tobytes() == context[k].tobytes() for k in context)
        self.contexts.append({key: value.copy() for key, value in actual.items()})
        return self.delegate.command(actual)


class Proposal(MppiProposal):
    def __init__(self, scenario, delegate, world, repair):
        super().__init__(scenario, delegate, False, world)
        self.enabled = True
        self.controller = ControllerProxy(self, Controller(self.E, selected_config(), known_healthy=False),
                                          EPISODES if repair else [])
        self.states = []

    def __call__(self, intended):
        sc = self.scenario
        self.states.append(dict(
            positions=torch.stack([a.state.pos for a in sc.world.agents], 1).detach().numpy().copy(),
            velocities=torch.stack([a.state.vel for a in sc.world.agents], 1).detach().numpy().copy(),
            stage=sc.stage.detach().numpy().copy(), complete=sc.episode_completed.detach().numpy().copy()))
        if self.calls == 80:
            raise PrefixComplete()
        return super().__call__(intended)
