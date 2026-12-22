"""Omit explicitly diagnostic logs during CMR copies; no new control theory."""
import copy
import torch

DIAGNOSTICS = ("heterogeneous_trace", "lead_compensation_trace", "delay_capacity_trace", "delay_tube_trace")


def diagnostic_lists(scenario):
    logs = [getattr(scenario, name) for name in DIAGNOSTICS if isinstance(getattr(scenario, name, None), list)]
    adapter = getattr(scenario, "joint_adapter", None)
    if adapter is not None:
        logs += [getattr(adapter, name) for name in ("trace", "command_rows")
            if isinstance(getattr(adapter, name, None), list)]
    return logs


def thin_diagnostic_fork(env):
    logs = diagnostic_lists(env.scenario)
    channel = env.scenario.heterogeneous_channel
    if any(log is channel.command_history for log in logs):
        raise ValueError("Diagnostic log aliases the causal actuator queue")
    fork = copy.deepcopy(env, {id(log): [] for log in logs})
    for original, cloned in zip(env.agents, fork.agents):
        assert original is not cloned
        for field in ("pos", "vel"):
            a, b = getattr(original.state, field), getattr(cloned.state, field)
            assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    assert fork.scenario.world is fork.world
    return fork
