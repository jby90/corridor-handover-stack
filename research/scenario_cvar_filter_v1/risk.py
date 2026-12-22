"""Ordinary empirical trajectory-CVaR, using the frozen free-flight channel."""
import numpy as np
import torch
from research.mppi_execution_reference_v1.model import RolloutModel

FIELDS = ('positions', 'velocities', 'queue', 'cache', 'gains', 'delays',
          'wall_centers', 'wall_angles')


def margin(points, centers, angles):
    pair_i, pair_j = torch.triu_indices(5, 5, 1, device=points.device)
    pair = torch.linalg.vector_norm(points[:, :, pair_i]-points[:, :, pair_j], dim=-1)-.14
    half = torch.tensor([[.6, 1.5], [.6, 1.5], [3., 0.], [3., 0.]], device=points.device)
    delta = points[:, :, :, None]-centers[:, :, None]
    cosine, sine = torch.cos(angles)[:, :, None], torch.sin(angles)[:, :, None]
    local = torch.stack((cosine*delta[..., 0]+sine*delta[..., 1],
                         -sine*delta[..., 0]+cosine*delta[..., 1]), -1)
    q = local.abs()-half
    sdf = torch.linalg.vector_norm(q.clamp_min(0), dim=-1)+q.amax(-1).clamp_max(0)
    wall = sdf-.07-(4/600)
    return torch.minimum(pair.amin((1, 2)), wall.amin((1, 2, 3)))


def loss_one(plan, p, v, queue, cache, gains, delays, centers, angles, held, noise):
    h = len(plan)
    model = RolloutModel(1, 1, 1, h, plan.device)
    model.g, model.d = gains[None, :, None], delays[None]
    model.held, model.noise = held[:, None], noise[:, None]
    state = torch.cat((p.flatten(), v.flatten(), queue.flatten(), cache.flatten()))[None]
    worst = .008-margin(p[None, None], centers[None, :1], angles[None, :1])[0]
    for t in range(h):
        state = model.dynamics(state, plan[t].flatten()[None], t)
        end = state[:, :10].reshape(1, 5, 2)
        points = torch.cat((model.last_positions, end[:, None]), 1)
        c = torch.stack((centers[t], centers[t], centers[t], centers[t+1]), 0)[None]
        a = torch.stack((angles[t], angles[t], angles[t], angles[t+1]), 0)[None]
        worst = torch.maximum(worst, .008-margin(points, c, a)[0])
    return worst


def cvar(losses, epsilon=.05):
    values = np.sort(np.asarray(losses, dtype=np.float64), axis=-1)[..., ::-1]
    weight = values.shape[-1]*epsilon
    whole = int(np.floor(weight))
    numerator = values[..., :whole].sum(-1)
    if whole < values.shape[-1]:
        numerator = numerator+(weight-whole)*values[..., whole]
    return numerator/weight


class Evaluator:
    def __init__(self, samples=64, seed=2026110517, device='cuda:0'):
        self.samples, self.device = samples, torch.device(device)
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.value_calls = self.jacobian_calls = self.scenario_trajectories = 0

    def bind(self, context, horizon):
        assert set(FIELDS).issubset(context)
        e = len(context['positions'])
        arrays = {key: torch.as_tensor(context[key], dtype=torch.long if key == 'delays' else torch.float32)
                  .detach().cpu() for key in FIELDS}
        assert arrays['queue'].shape == (e, 5, 3, 2)
        assert arrays['wall_centers'].shape == (e, horizon+1, 4, 2)
        p = torch.as_tensor(context['hold_probability'], dtype=torch.float32).detach().cpu()
        sigma = torch.as_tensor(context['sigma'], dtype=torch.float32).detach().cpu()
        held = torch.rand((e, self.samples, horizon, 5), generator=self.generator) < p[:, None, None]
        noise = torch.randn((e, self.samples, horizon, 5, 2), generator=self.generator)*sigma[:, None, None, :, None]
        self.arguments = tuple(arrays[k].repeat_interleave(self.samples, 0).to(self.device) for k in FIELDS)
        self.arguments += (held.reshape(e*self.samples, horizon, 5).to(self.device),
                           noise.reshape(e*self.samples, horizon, 5, 2).to(self.device))
        self.e, self.horizon = e, horizon

    def evaluate(self, plans, gradient=False):
        x = torch.as_tensor(plans, dtype=torch.float32, device=self.device)
        assert x.shape == (self.e, self.horizon, 5, 2)
        repeated = x.repeat_interleave(self.samples, 0)
        if gradient:
            derivative, value = torch.vmap(torch.func.grad_and_value(loss_one))(
                repeated, *self.arguments)
            self.jacobian_calls += 1
            jac = derivative.reshape(self.e, self.samples, -1).detach().cpu().numpy().astype(np.float64)
        else:
            with torch.no_grad():
                value = torch.vmap(loss_one)(repeated, *self.arguments)
            self.value_calls += 1
            jac = None
        self.scenario_trajectories += self.e*self.samples
        losses = value.reshape(self.e, self.samples).detach().cpu().numpy().astype(np.float64)
        assert np.isfinite(losses).all()
        if jac is not None:
            assert np.isfinite(jac).all()
        return losses, jac
