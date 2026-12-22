"""Root-only one-command interventions; ordinary feedback remains unchanged."""
import numpy as np
import torch

ACTIVE = None


class Tap:
    def __init__(self, scenario, actual):
        self.scenario, self.actual = scenario, actual

    def __call__(self, intended):
        if ACTIVE is None:
            raise RuntimeError("No active intervention context")
        if self.scenario is ACTIVE.scenario:
            ACTIVE.before_actuation(intended)
        return self.actual(intended)


class Injection:
    def __init__(self, source=None, command=None, nominal=None, positions=None):
        self.source, self.command, self.nominal, self.positions = source, command, nominal, positions
        self.scenario = None
        self.events = []

    def __enter__(self):
        global ACTIVE
        if ACTIVE is not None:
            raise RuntimeError("Nested root intervention")
        ACTIVE = self
        return self

    def register(self, scenario):
        if self.scenario is not None:
            raise RuntimeError("Root already registered")
        self.scenario = scenario
        scenario.joint_adapter.apply_real = Tap(scenario, scenario.joint_adapter.apply_real)

    def before_actuation(self, intended):
        frame = self.scenario.heterogeneous_channel.step_index
        if self.source is None or frame != self.source["frame"]:
            return
        if self.events:
            raise AssertionError("Duplicate real query")
        episode = self.source["episode"]
        before = intended[episode].detach().cpu().numpy().copy()
        positions = torch.stack([a.state.pos for a in self.scenario.world.agents], 1)[episode].detach().cpu().numpy()
        np.testing.assert_array_equal(before, self.nominal)
        np.testing.assert_array_equal(positions, self.positions)
        after = np.asarray(self.command, dtype=np.float32)
        if after.shape != before.shape or not np.isfinite(after).all() or np.abs(after).max() > 1:
            raise ValueError("Invalid physical pulse")
        intended[episode].copy_(torch.as_tensor(after, device=intended.device, dtype=intended.dtype))
        self.events.append(dict(frame=frame, episode=episode, before=before.tolist(), after=after.tolist(),
            maximum_change=float(np.max(np.abs(after - before)))))

    def __exit__(self, *unused):
        global ACTIVE
        ACTIVE = None
