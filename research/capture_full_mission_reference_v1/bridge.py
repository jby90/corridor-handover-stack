"""Ordinary root-only capture bridge, with actual-issued queue commitment."""
import time
import numpy as np
from research.rotating_capture_reference_v1.planner import query
from research.capture_tracking_reference_v1.controller import Tracker
from research.strong_reference_seed_transfer_v1.analysis.profile import canonical_templates
from research.mppi_solver_diagnostic_v1.model import KEYS


class Bridge:
    def __init__(self, environments, *, enabled=True, planner=query):
        self.e, self.enabled, self.planner = environments, enabled, planner
        self.attempted = np.zeros(environments, bool)
        self.active, self.pending = {}, []
        self.previous = None
        self.events, self.rows, self.plans = [], [], []

    def modify(self, base, context, *, frame, stage, previous_stage, distance, command, direction):
        if set(context) != set(KEYS):
            raise ValueError('Only inherited public predictive context allowed')
        base = np.asarray(base)
        if base.shape != (self.e, 5, 2):
            raise ValueError('Original bounded five-agent proposal batch required')
        if self.pending:
            raise RuntimeError('Previous root must commit actual issued commands')
        started = time.perf_counter()
        stage, previous_stage, distance, command, direction = map(np.asarray, (stage, previous_stage, distance, command, direction))
        now = dict(centers=np.array(context['wall_centers'][:, 0], copy=True),
                   angles=np.array(context['wall_angles'][:, 0], copy=True), direction=direction.copy())
        used, activated, expired = np.zeros(self.e, bool), np.zeros(self.e, bool), np.zeros(self.e, bool)
        try:
            if self.enabled:
                for ep in list(self.active):
                    tracker = self.active[ep]
                    reason = 'stage_changed' if stage[ep] != 1 else 'plan_exhausted' if tracker.step == len(tracker.nominal) else None
                    if reason:
                        self.events.append(dict(kind='exit', episode=ep, root=int(frame), reason=reason, steps=tracker.step))
                        expired[ep] = reason == 'plan_exhausted'
                        del self.active[ep]
                if self.previous is not None:
                    ready = (stage == 1) & (previous_stage == 1) & (distance <= np.float32(.16)) & ~self.attempted
                    for ep0 in np.flatnonzero(ready):
                        ep = int(ep0)
                        self.attempted[ep] = True
                        d = self.previous['direction'][ep]
                        rotation = np.array([[d[0], -d[1]], [d[1], d[0]]], dtype=np.float32)
                        local = np.einsum('k,kij->ij', command[ep], canonical_templates())
                        public = {k: np.array(context[k][ep], copy=True) for k in ('positions', 'velocities', 'queue', 'gains', 'delays', 'target')}
                        public.update(slots=local@rotation.T,
                            wall_centers_history=np.stack((self.previous['centers'][ep], now['centers'][ep])),
                            wall_angles_history=np.stack((self.previous['angles'][ep], now['angles'][ep])))
                        event = dict(kind='entry', episode=ep, root=int(frame), queries=[], accepted=False,
                            public_center_distance=float(distance[ep]))
                        self.events.append(event)
                        for horizon in (12, 20):
                            result, plan = self.planner((public, horizon))
                            event['queries'].append(result)
                            if result['accepted']:
                                tracker = Tracker(public, plan, enabled=True)
                                self.active[ep] = tracker
                                activated[ep] = True
                                event.update(accepted=True, horizon=horizon,
                                    tracker_construction_seconds=tracker.construction_seconds)
                                self.plans.append(dict(episode=ep, root=int(frame), horizon=horizon,
                                    commands=plan.copy(), context=public))
                                break
            proposed = base if not self.active else base.copy()
            for ep, tracker in self.active.items():
                np.testing.assert_array_equal(tracker.queue, context['queue'][ep])
                proposed[ep] = tracker.command(context['positions'][ep], context['velocities'][ep])
                self.pending.append(ep)
                used[ep] = True
            self.rows.append(dict(frame=np.full(self.e, frame), stage=stage.copy(), previous_stage=previous_stage.copy(),
                distance=distance.copy(), attempted=self.attempted.copy(), active=used, activated=activated, exhausted=expired,
                mpc_proposed=base.copy(), overlay_proposed=proposed.copy(),
                proposal_change_norm=np.linalg.norm(proposed-base, axis=(-1, -2)),
                qp_change_norm=np.zeros(self.e), elapsed_seconds=np.full(self.e, time.perf_counter()-started)))
            return proposed
        finally:
            self.previous = now

    def commit(self, final):
        final = np.asarray(final)
        if final.shape != (self.e, 5, 2) or not np.isfinite(final).all() or np.abs(final).max() > 1:
            raise ValueError('Actual bounded issued batch required')
        for ep in self.pending:
            tracker = self.active[ep]
            self.rows[-1]['qp_change_norm'][ep] = np.linalg.norm(final[ep]-tracker.queue[:, -1])
            # The proposal is not sent until the inherited final QP has finished.
            tracker.queue[:, -1] = final[ep]
        self.pending = []
