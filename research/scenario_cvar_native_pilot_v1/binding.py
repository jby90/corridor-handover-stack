import numpy as np


class BatchProjection:
    """Return exactly the sampled-filter command at the original actuator hook."""
    def __init__(self, context, plans, row):
        self.context, self.plans, self.row = context, plans, row
        self.calls = 0

    def __call__(self, positions, velocities, history, command, gains, delays, masses,
                 drags, walls, radius, wall_padding, max_speeds, *, dt, substeps, config):
        e = self.calls
        self.calls += 1
        assert e < len(self.plans)
        for actual, key in ((positions, 'positions'), (velocities, 'velocities'),
                            (gains, 'gains'), (delays, 'delays')):
            np.testing.assert_array_equal(np.asarray(actual), self.context[key][e])
        np.testing.assert_array_equal(np.stack(history[-3:], 1), self.context['queue'][e])
        assert dt == .1 and substeps == 3 and radius == .07
        assert abs(wall_padding-4/600) < 1e-10 and config.clearance == .008
        assert np.all(np.asarray(masses) == 1) and np.all(np.asarray(drags) == .25)
        assert np.all(np.asarray(max_speeds) == .8) and len(walls) == 4
        for i, wall in enumerate(walls):
            np.testing.assert_array_equal(np.asarray(wall['centers']).astype(np.float32),
                self.context['wall_centers'][e, :config.horizon, i])
            np.testing.assert_array_equal(np.asarray(wall['angles']).astype(np.float32),
                self.context['wall_angles'][e, :config.horizon, i])
        feasible = self.row['sampled_feasible'][e]
        output = self.plans[e, 0].copy()
        diagnostic = dict(accepted=feasible, triggered=self.row['before_CVaR_m'][e] > 1e-5,
            baseline_min_margin_m=self.row['before_minimum_padded_margin_m'][e],
            candidate_min_margin_m=self.row['after_minimum_padded_margin_m'][e], solver=[],
            reason='empirical_CVaR_verified' if feasible else 'empirical_CVaR_relaxation_reported',
            max_command_change=float(np.abs(output-np.asarray(command)).max()),
            checked_time_samples=49, empirical_CVaR_m=self.row['after_CVaR_m'][e],
            scenario_count=64, safety_certified=False,
            safety_scope='public-point64-scenario CVaR; no population or recursive guarantee',
            old_point_QP_replaced_at_root=True, subsequent_projection=False)
        return output, diagnostic
