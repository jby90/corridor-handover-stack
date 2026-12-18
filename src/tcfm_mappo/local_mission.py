"""Ordinary scan-driven mission baseline with a route-aligned corridor prior."""

import numpy as np
import torch
from functools import lru_cache

from .active_scan import filter_sensing_forces, sensing_targets
from .scan_geometry import RouteAlignedScanMap
from .scan_faces import end_faces
from .scan_aperture import aperture_from_rays
from .safety import contact_safe_funnel_slope, project_cbf_forces
from .reference_benchmark import all_permutations


@lru_cache(maxsize=4)
def _permutations(n):
    if n > 7:
        raise ValueError("Exact assignment pilot is limited to at most seven agents")
    return all_permutations(n).numpy()


def assignment_error(local_positions, slots):
    cost = np.linalg.norm(local_positions[:, None] - slots[None], axis=-1)
    permutations = _permutations(len(slots))
    scores = cost[np.arange(len(slots))[None], permutations].mean(-1)
    columns = permutations[scores.argmin()]
    rows = np.arange(len(slots))
    return float(cost[rows, columns].mean()), slots[columns]


class LocalMissionControl:
    def __init__(self, initial_positions, waypoints, commands, templates, masses,
                 radius=.07, dt=.1, contact_padding=.006):
        self.waypoints = np.asarray(waypoints).copy()
        self.commands = np.asarray(commands).copy()
        self.templates = np.asarray(templates).copy()
        self.masses = torch.as_tensor(masses, dtype=torch.float32)
        self.radius, self.dt, self.contact_padding = radius, dt, contact_padding
        self.batch, self.n, _ = initial_positions.shape
        self.origins = np.asarray(initial_positions).mean(1)
        self.directions = self.waypoints[:, 2] - self.waypoints[:, 0]
        self.directions /= np.linalg.norm(self.directions, axis=-1, keepdims=True)
        self.maps = [RouteAlignedScanMap(o, d) for o, d in zip(self.origins, self.directions)]
        self.stage = np.zeros(self.batch, dtype=int)
        self.done = np.zeros(self.batch, dtype=bool)
        self.entries = np.full(self.batch, np.nan)
        self.exits = np.full(self.batch, np.nan)
        self.lower = np.full(self.batch, np.nan)
        self.upper = np.full(self.batch, np.nan)
        self.histories = [[] for _ in range(self.batch)]
        self.probe_initial = np.asarray(initial_positions).copy()
        self.probe_age = np.zeros(self.batch, dtype=int)
        self.probe_started = np.zeros(self.batch, dtype=bool)

    def _ingest(self, e, p, angles, ranges):
        m = self.maps[e]
        estimate = m.observe(p, angles, ranges)
        local_p = (p - self.origins[e]) @ m.basis
        origins = np.broadcast_to(local_p[:, None], ranges.shape + (2,)).copy()
        theta = np.arctan2(self.directions[e, 1], self.directions[e, 0])
        rays = (origins, angles - theta, ranges.copy())
        self.histories[e].append(rays)
        newly_seen = np.isnan(self.entries[e]) and estimate["entry_x"] is not None
        if newly_seen:
            self.entries[e] = estimate["entry_x"]
        if np.isfinite(self.entries[e]):
            for ro, an, ra in self.histories[e] if newly_seen else [rays]:
                free = aperture_from_rays(ro, an, ra, self.entries[e])
                if free["lower_y"] is not None:
                    self.lower[e] = free["lower_y"] if np.isnan(self.lower[e]) else min(self.lower[e], free["lower_y"])
                    self.upper[e] = free["upper_y"] if np.isnan(self.upper[e]) else max(self.upper[e], free["upper_y"])
            # The model prior is two straight, parallel, static corridor walls.
            if estimate["width"] is not None:
                self.lower[e], self.upper[e] = estimate["lower_y"], estimate["upper_y"]
            points = np.array(list(m.cloud.values())).reshape(-1, 2)
            transverse = end_faces(points, estimate["lower_y"], estimate["upper_y"], m.config)
            exits = [x for x in transverse if x > self.entries[e] + .08]
            if exits:
                self.exits[e] = min(exits)

    def forces(self, positions, velocities, angles, ranges):
        forces = np.zeros_like(positions)
        phases, residuals = [], []
        for e in range(self.batch):
            p, v = positions[e], velocities[e]
            self._ingest(e, p, angles[e], ranges[e])
            origin, direction, basis = self.origins[e], self.directions[e], self.maps[e].basis
            stage = self.stage[e]
            command = self.commands[e, stage].argmax()
            center = p.mean(0)
            local = (p - center) @ basis
            _, task_slots = assignment_error(local, self.templates[command])
            target = self.waypoints[e, stage].copy()
            if stage == 1:
                target += .12 * direction
            slots = task_slots @ basis.T
            nominal = .95 * (target[None] - center) + .5 * (slots - (p - center)) - v
            phase = "task"
            width = self.upper[e] - self.lower[e]
            known = np.isfinite(self.entries[e]) and np.isfinite(width) and width >= 2 * self.radius + .06
            if stage == 1 and not known:
                phase = "probe"
                if not self.probe_started[e]:
                    self.probe_initial[e] = p
                    self.probe_started[e] = True
                self.probe_age[e] += 1
                if np.isfinite(self.entries[e]):
                    lateral = (self.lower[e] + self.upper[e]) / 2 if np.isfinite(width) else float(((center - origin) @ basis)[1])
                    probe_target = sensing_targets(torch.tensor(self.probe_initial[e:e + 1]),
                        torch.tensor(origin[None]), torch.tensor(direction[None]), torch.tensor([self.entries[e]]),
                        torch.tensor([lateral]), "column", self.probe_age[e] * self.dt)[0].numpy()
                    nominal = 2 * (probe_target - p) - 2 * v
            if stage == 1 and known:
                local_p = (p - origin) @ basis
                cleared = np.isfinite(self.exits[e]) and local_p[:, 0].min() > self.exits[e] + .10
                if not cleared:
                    phase = "transit"
                    rank = np.argsort(np.argsort(-local_p[:, 0]))
                    column = np.stack([.20 * ((self.n - 1) / 2 - rank), np.zeros(self.n)], -1) @ basis.T
                    target_local = (target - origin) @ basis
                    target_local[1] = (self.lower[e] + self.upper[e]) / 2
                    target = origin + target_local @ basis.T
                    nominal = .95 * (target[None] - center) + .5 * (column - (p - center)) - v
                else:
                    phase = "restore"
            pt, vt, nt = (torch.as_tensor(x[None], dtype=torch.float32) for x in (p, v, nominal))
            if known and stage >= 1:
                end = self.exits[e]
                if not np.isfinite(end):
                    end = max(float(((p - origin) @ basis)[:, 0].max()), float(((self.waypoints[e, 1] - origin) @ basis)[0])) + .8
                length = float(end - self.entries[e])
                map_center = origin + np.array([(end + self.entries[e]) / 2, (self.lower[e] + self.upper[e]) / 2]) @ basis.T
                widths = torch.tensor([width], dtype=torch.float32)
                slope = contact_safe_funnel_slope(.5, widths, self.radius, .03, self.contact_padding)
                force, diagnostic = project_cbf_forces(pt, vt, nt, torch.tensor(map_center[None], dtype=torch.float32),
                    torch.tensor(direction[None], dtype=torch.float32), widths, length, self.radius,
                    masses=self.masses, pair_margin=.02, wall_margin=.03, lookahead=.7,
                    funnel_slope=slope, k0=16., k1=8., iterations=12)
                residual = diagnostic["max_residual"]
            else:
                entry = self.entries[e] if np.isfinite(self.entries[e]) else 1e6
                force, residual = filter_sensing_forces(pt, vt, nt, torch.tensor(origin[None], dtype=torch.float32),
                    torch.tensor(direction[None], dtype=torch.float32), torch.tensor([entry], dtype=torch.float32), self.masses)
            forces[e] = force[0].numpy()
            phases.append(phase)
            residuals.append(float(residual[0]))
        return forces, {"phase": phases, "residual": residuals, "entry": self.entries.copy(),
                        "exit": self.exits.copy(), "lower": self.lower.copy(), "upper": self.upper.copy()}

    def accept(self, positions):
        before = self.stage.copy()
        errors, reached = [], []
        for e, p in enumerate(positions):
            center = p.mean(0)
            command = self.commands[e, before[e]].argmax()
            error, _ = assignment_error((p - center) @ self.maps[e].basis, self.templates[command])
            hit = np.linalg.norm(center - self.waypoints[e, before[e]]) <= .16 and error <= .16
            if hit and not self.done[e]:
                if self.stage[e] == 2:
                    self.done[e] = True
                else:
                    self.stage[e] += 1
            errors.append(error)
            reached.append(hit)
        return before, np.array(errors), np.array(reached)
