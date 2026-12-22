import numpy as np
import torch
from research.mppi_execution_reference_v1.model import RolloutModel
from research.mppi_solver_diagnostic_v1.model import initial


def plans_at(payload, root):
    selected = payload['selected_plan'][root].copy()
    shifted = np.roll(payload['selected_plan'][root - 1], -1, axis=1).copy()
    shifted[:, -1] = 0
    nominal = np.repeat(payload['nominal'][root, :, None], selected.shape[1], axis=1)
    return np.stack((selected, shifted, nominal, np.zeros_like(selected)), axis=1)


def shocks(context, replicas, horizon, generator, device):
    e = len(context['positions'])
    p = torch.as_tensor(context['hold_probability'], device=device, dtype=torch.float32)
    sigma = torch.as_tensor(context['sigma'], device=device, dtype=torch.float32)
    held = torch.rand((horizon, e, replicas, 5), generator=generator, device=device) < p[None, :, None]
    noise = torch.randn((horizon, e, replicas, 5, 2), generator=generator, device=device) * sigma[None, :, None, :, None]
    return held, noise


@torch.no_grad()
def evaluate(context, plans, held, noise, device):
    e, k, h = plans.shape[:3]
    m = held.shape[2]
    assert tuple(held.shape) == (h, e, m, 5)
    assert tuple(noise.shape) == (h, e, m, 5, 2)
    model = RolloutModel(e, m, k, h, device)
    devices = [torch.device(device).index or 0] if torch.device(device).type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        model.prepare(context)
    model.held = held[:, :, :, None].expand(-1, -1, -1, k, -1).reshape(h, e * m * k, 5)
    model.noise = noise[:, :, :, None].expand(-1, -1, -1, k, -1, -1).reshape(h, e * m * k, 5, 2)
    state = initial(model.context).repeat_interleave(m * k, dim=0)
    commands = torch.as_tensor(plans, device=device, dtype=torch.float32)
    total = torch.zeros((e, m, k), device=device, dtype=torch.float32)
    for t in range(h):
        action = commands[:, None, :, t].expand(-1, m, -1, -1, -1).reshape(e * m * k, 10)
        state = model.dynamics(state, action, t)
        total += model.raw_cost(state, action, t).reshape(e, m, k)
    assert torch.isfinite(total).all()
    return total.cpu().numpy().copy()
