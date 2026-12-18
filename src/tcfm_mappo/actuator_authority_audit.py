"""Oracle channel sensitivity for local actuator diagnostics."""

from __future__ import annotations

import copy

import torch


def pair_channel_authority(channel, commands, episode, pair, axis, masses):
    """Condition on actual shocks; return channel extrema, not safe trajectories.

    Commands are archived future channel inputs for non-target robots. Target
    robots receive sustained opposite box-extremal inputs along a fixed axis.
    """
    if commands.ndim != 4 or commands.shape[-1] != 2 or len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError("commands must be [steps, batch, agents, 2] with two distinct target robots")
    if not torch.isclose(torch.linalg.vector_norm(axis), axis.new_tensor(1.0), atol=1e-5):
        raise ValueError("axis must be a unit vector")
    if (masses <= 0).any():
        raise ValueError("masses must be positive")
    high_channel = copy.deepcopy(channel)
    low_channel = copy.deepcopy(channel)
    baseline_channel = copy.deepcopy(channel)
    upper = []
    lower = []
    baseline = []
    sensitivity = []
    for current in commands:
        hi = current.clone()
        lo = current.clone()
        hi[episode, pair[0]] = axis.sign()
        hi[episode, pair[1]] = -axis.sign()
        lo[episode, pair[0]] = -axis.sign()
        lo[episode, pair[1]] = axis.sign()
        high, _ = high_channel.apply(hi)
        low, _ = low_channel.apply(lo)
        unchanged, _ = baseline_channel.apply(current)

        def radial(delivered):
            relative = delivered[episode, pair[0]] / masses[pair[0]] - delivered[episode, pair[1]] / masses[pair[1]]
            return (relative * axis).sum()

        upper.append(radial(high))
        lower.append(radial(low))
        baseline.append(radial(unchanged))
        sensitivity.append(torch.linalg.vector_norm(
            high[episode, list(pair)] - low[episode, list(pair)], dim=-1
        ) > 1e-7)
    response = torch.stack(sensitivity)
    earliest = []
    for robot in range(2):
        indexes = response[:, robot].nonzero().flatten()
        earliest.append(int(indexes[0]) if indexes.numel() else None)
    return {
        "radial_acceleration_upper": torch.stack(upper),
        "radial_acceleration_lower": torch.stack(lower),
        "radial_acceleration_factual_channel": torch.stack(baseline),
        "earliest_command_response_steps": earliest,
    }
