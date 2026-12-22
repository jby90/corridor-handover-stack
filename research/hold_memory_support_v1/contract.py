"""Enforce a finite command tube; this class alone does NOT certify safety."""

import numpy as np


class FiniteCommandContract:
    def __init__(self, start_step, centers, radii):
        self.centers = np.asarray(centers, dtype=float).copy()
        self.radii = np.asarray(radii, dtype=float).copy()
        if self.centers.ndim != 3 or self.centers.shape != self.radii.shape or not len(self.centers):
            raise ValueError("Expected nonempty [horizon, robots, 2] tube")
        if self.centers.shape[-1] != 2 or not np.isfinite(self.centers).all() or not np.isfinite(self.radii).all():
            raise ValueError("Invalid command tube")
        if (self.radii < 0).any() or (np.abs(self.centers)+self.radii > 1+1e-12).any():
            raise ValueError("Tube exceeds normalized actuator command bounds")
        self.start_step = int(start_step)
        self.next_step = int(start_step)

    @property
    def expiry(self):
        return self.start_step+len(self.centers)

    def consume(self, step, proposed):
        if step != self.next_step:
            raise ValueError("Commands must be consumed exactly once in order")
        if step >= self.expiry:
            raise RuntimeError("Contract expired: no certified continuation, do not invent a safe fallback")
        proposed = np.asarray(proposed, dtype=float)
        if proposed.shape != self.centers.shape[1:] or not np.isfinite(proposed).all():
            raise ValueError("Invalid proposed command")
        offset = step-self.start_step
        low, high = self.centers[offset]-self.radii[offset], self.centers[offset]+self.radii[offset]
        applied = np.clip(proposed, low, high)
        self.next_step += 1
        return applied, dict(maximum_change=float(np.max(np.abs(applied-proposed))),
                            remaining_steps=self.expiry-self.next_step)

    def narrow_remaining(self, centers, radii):
        """Only set inclusion inherits the old contract; cannot extend expiry."""
        centers, radii = np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)
        offset = self.next_step-self.start_step
        old_c, old_r = self.centers[offset:], self.radii[offset:]
        if centers.shape != old_c.shape or radii.shape != old_r.shape:
            raise ValueError("Cannot extend or shorten a contract through narrowing")
        if not np.isfinite(centers).all() or not np.isfinite(radii).all() or (radii < 0).any():
            raise ValueError("Invalid narrowed tube")
        if (centers-radii < old_c-old_r-1e-12).any() or (centers+radii > old_c+old_r+1e-12).any():
            raise ValueError("New tube is not contained in the prior certificate")
        self.centers[offset:], self.radii[offset:] = centers, radii
