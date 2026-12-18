from time import perf_counter
import numpy as np
import torch
from research.B_native_restoration_baseline_v1.common import ROOT
from tcfm_mappo.safety import _build_cbf_constraints
from research.B_native_restoration_baseline_v1.kernel import solve
from research.B_ordinary_restoration_audit_v1.restoration import TIE_BAND


class Projector:
    def __init__(self):
        self.rows, self.failures = [], []
        self.frame = None

    def __call__(self, positions, velocities, nominal_forces, corridor_center,
                 corridor_direction, corridor_width, corridor_length, agent_radius,
                 *, masses=None, max_force=1., iterations=12, **kwargs):
        started = perf_counter()
        batch, agents, _ = positions.shape
        assert agents == 5 and max_force == 1. and iterations == 12
        assert corridor_length == 1.2 and agent_radius == .07
        if masses is None:
            masses = torch.ones(agents, dtype=positions.dtype, device=positions.device)
        normals, bounds, active = _build_cbf_constraints(positions, velocities, corridor_center,
            corridor_direction, corridor_width, corridor_length, agent_radius,
            masses.to(positions).reshape(1, agents, 1), **kwargs)
        to_np = lambda x: x.detach().cpu().numpy().copy()
        a, b, mask, nominal = [to_np(x) for x in (normals.reshape(batch, 20, 10), bounds, active, nominal_forces)]
        answers = []
        for scene in range(batch):
            try:
                answers.append(solve(a[scene], b[scene], mask[scene], nominal[scene]))
            except Exception as exc:
                self.failures.append(dict(frame=self.frame, scene=scene, error=repr(exc),
                    completed_scenes_in_batch=len(answers), elapsed_seconds=perf_counter()-started))
                raise
        double = np.stack([value['control'] for value in answers]).reshape(batch, 5, 2)
        controls = torch.as_tensor(double, device=positions.device, dtype=positions.dtype).clamp(-1, 1)
        values = torch.einsum('bmnd,bnd->bm', normals, controls)
        residual = torch.where(active, torch.relu(bounds-values), 0.)
        counts = active.to(positions.dtype).sum(-1)
        diagnostics = dict(mean_intervention=torch.linalg.vector_norm(controls-nominal_forces, dim=-1).mean(-1),
            max_residual=residual.amax(-1), mean_residual=residual.sum(-1)/counts.clamp_min(1),
            active_constraints=counts)
        cast = to_np(controls)
        actual_violation = np.maximum(np.where(mask, b-np.einsum('bmn,bn->bm', a.astype(np.float64),
            cast.astype(np.float64).reshape(batch, 10)), 0.), 0.).max(-1)
        row = dict(frame=np.full(batch, self.frame if self.frame is not None else -1),
            normals=a, bounds=b, active=mask, nominal=nominal, checked_double=double,
            positions=to_np(positions), velocities=to_np(velocities),
            corridor_center=to_np(corridor_center), corridor_direction=to_np(corridor_direction),
            corridor_width=to_np(corridor_width),
            masses=np.broadcast_to(to_np(masses).reshape(1, agents), (batch, agents)).copy(),
            cast_controls=cast, actual_original_violation=actual_violation,
            cast_maximum_difference=np.abs(double-cast.astype(np.float64)).max((1, 2)))
        for key in ('pair_margin', 'wall_margin', 'lookahead', 'k0', 'k1'):
            row[key] = np.full(batch, float(kwargs[key]), np.float64)
        row['funnel_slope'] = to_np(torch.as_tensor(kwargs['funnel_slope'], dtype=positions.dtype, device=positions.device).expand(batch))
        row['corridor_center_velocity'] = to_np(kwargs.get('corridor_center_velocity', torch.zeros_like(corridor_center)))
        for key in ('corridor_angular_velocity', 'corridor_width_velocity'):
            row[key] = to_np(kwargs.get(key, torch.zeros_like(corridor_width)))
        for key, value in diagnostics.items():
            row[key] = to_np(value)
        for key in ('qp_dual', 'qp_checks', 'lp_dual', 'lp_point', 'lp_checks', 'minimum_slack',
                    'primary_QP_failed', 'lp_seconds', 'primary_QP_seconds',
                    'alternate_QP_seconds', 'total_seconds', 'original_violation'):
            row[key] = np.stack([value[key] for value in answers])
        row['cast_slack_excess'] = np.maximum(actual_violation-row['minimum_slack']-TIE_BAND, 0.)
        row['projection_batch_seconds'] = np.full(batch, perf_counter()-started)
        self.rows.append(row)
        return controls, diagnostics
