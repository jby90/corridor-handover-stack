"""Past-endpoint-only standard model repair; no latent plant inputs."""
import random
from contextlib import contextmanager

import numpy as np
import torch

from research.endpoint_execution_inverse_v1.field_from_endpoints import NativeField
from research.endpoint_history_gate_v1.observer import endpoint_branch
from research.mode_evidence_hypothesis_v1.evidence import ModeEvidence
from research.motion_observation_contract_v1.observer import last_force_box
from research.response_consistency_v1.repair import parameter_projection


@contextmanager
def isolated_auxiliary_rng():
    py, npstate = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            yield
    finally:
        random.setstate(py)
        np.random.set_state(npstate)


class CausalEngine:
    def __init__(self):
        with isolated_auxiliary_rng():
            self.field = NativeField()
            self.evidence = ModeEvidence(48, 5, decoded=False, fresh_only=True)
        self.previous = None
        self.rows = []

    def prepare(self, context, previous_command=None, previous_free=None):
        p, v = context['positions'], context['velocities']
        if p.shape != (48, 5, 2) or v.shape != p.shape:
            raise ValueError('Original batch48 semantics required')
        lower, upper = np.zeros_like(p), np.zeros_like(p)
        eligible = np.zeros((48, 5), bool)
        invalid_count = 0
        if self.previous is not None:
            if previous_command is None or previous_free is None:
                raise ValueError('Completed command and predictable gate required')
            p0, v0, centers, angles = self.previous
            for i, wall in enumerate(self.field.world.landmarks):
                wall.set_pos(torch.as_tensor(centers[:, i]), batch_index=None)
                wall.set_rot(torch.as_tensor(angles[:, i, None]), batch_index=None)
            c0 = self.field(p0)
            c2 = self.field(p.astype(float)-v.astype(float)/30)
            old = last_force_box(v0, v, previous_free, [1.]*5, [.25]*5, [.8]*5)
            lower, upper = old['lower'].copy(), old['upper'].copy()
            invalid_count = int(old['inconsistent'].sum())
            lower[old['inconsistent']], upper[old['inconsistent']] = -1., 1.
            for e in range(48):
                walls = [dict(centers=centers[e, i:i+1], angles=angles[e, i:i+1],
                              length=1.2 if i < 2 else 6., width=3. if i < 2 else 0.) for i in range(4)]
                branch = endpoint_branch(p0[e], v0[e], p[e], v[e], c0[e], c2[e], walls)
                if branch['inconsistent'].any():
                    raise RuntimeError('Endpoint inverse contradiction; no truth-based reset')
                lower[e] = np.maximum(lower[e], branch['lower'])
                upper[e] = np.minimum(upper[e], branch['upper'])
                eligible[e] = branch['eligible']
            if (lower > upper).any():
                raise RuntimeError('Disjoint observation boxes')
            self.evidence.update(previous_command, lower, upper)

        possible = self.evidence.decoder.healthy_possible
        known = ((~possible).sum(-1) == 2)[:, None] & possible
        keep = torch.ones_like(self.evidence.valid)
        mask = torch.as_tensor(known, device=self.evidence.device)
        keep[mask] = False
        keep[:, :, 0, -1] |= mask
        self.evidence.valid &= keep
        valid = self.evidence.valid.cpu().numpy().copy()
        gain, delay = parameter_projection(valid, *self.evidence.gain_edges(), context['gains'], context['delays'])
        repair = dict(gains=np.where(known, 1., gain), delays=np.where(known, 0, delay),
                      cache=(lower+upper)/2,
                      hold_probability=np.where(known, 0., context['hold_probability']),
                      sigma=np.where(known, 0., context['sigma']))
        repair = {key: np.asarray(value, dtype=context[key].dtype) for key, value in repair.items()}
        self.rows.append(dict(lower=lower.copy(), upper=upper.copy(), eligible=eligible,
                              known=known.copy(), valid=valid,
                              old_invalid=np.array(invalid_count), **repair))
        # Whitelist only measured current geometry, not future prediction poses.
        self.previous = (p.copy(), v.copy(), context['wall_centers'][:, 0].copy(),
                         context['wall_angles'][:, 0].copy())
        return repair


def forwarded_context(context, repair, episodes):
    out = dict(context)
    for key, value in repair.items():
        out[key] = context[key].copy()
        out[key][episodes] = value[episodes]
    return out
