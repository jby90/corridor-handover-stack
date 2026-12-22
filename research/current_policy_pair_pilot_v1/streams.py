"""Refresh only future physical draws; never put latent state into policy inputs."""
import hashlib
import numpy as np
import torch
from research.current_policy_pair_pilot_v1.common import seed


def array_hash(value):
    x = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return hashlib.sha256(x.tobytes()).hexdigest()


def refresh(channel, root, sample):
    assert channel.step_index == root and channel.enabled
    assert channel.condition.name == 'dual_mixed'
    assert channel.condition.noise_std == .04 and channel.condition.hold_probability == .15
    assert channel.condition.failed_gain == .4 and channel.condition.failed_delay == 3
    before = {k: array_hash(getattr(channel, k)) for k in ('gains', 'delays', 'previous_delivered')}
    past = (array_hash(channel.force_noise[:root]), array_hash(channel.hold_table[:root]))
    generator = torch.Generator(device='cpu').manual_seed(seed(root, sample))
    n = channel.horizon-root
    noise = torch.randn((n, channel.batch_size, channel.n_agents, 2),
                        generator=generator, dtype=channel.dtype)*channel.condition.noise_std
    held = torch.rand((n, channel.batch_size, channel.n_agents),
                      generator=generator) < channel.condition.hold_probability
    failed = channel.failed_mask.cpu()
    channel.force_noise[root:].copy_((noise*failed[None, ..., None]).to(channel.device))
    channel.hold_table[root:].copy_((held & failed[None]).to(channel.device))
    assert before == {k: array_hash(getattr(channel, k)) for k in before}
    assert past == (array_hash(channel.force_noise[:root]), array_hash(channel.hold_table[:root]))
    return dict(seed=seed(root, sample), past_sha256=past,
        future_noise_sha256=array_hash(channel.force_noise[root:]),
        future_hold_sha256=array_hash(channel.hold_table[root:]),
        latent_parameters_unchanged=True, future_noise_clipped=False)
