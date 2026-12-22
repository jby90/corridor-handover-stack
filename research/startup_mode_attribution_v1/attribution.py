import numpy as np

NAMES = ('healthy_substitution', 'fault_substitution', 'forced_ambiguous_fallback',
         'role_possible_fallback', 'forced_other_fallback', 'public_inconsistent')


def partition(healthy_possible, mode_count, substituted_healthy, substituted_fault, inconsistent):
    h, count = np.asarray(healthy_possible, bool), np.asarray(mode_count)
    healthy, fault = np.asarray(substituted_healthy, bool), np.asarray(substituted_fault, bool)
    bad = np.broadcast_to(np.asarray(inconsistent, bool)[..., None], h.shape)
    if (healthy & fault).any() or ((healthy | fault) & bad).any():
        raise ValueError('Mutually exclusive consistent substitutions required')
    fallback = ~healthy & ~fault & ~bad
    masks = (healthy, fault, fallback & ~h & (count > 1),
             fallback & h, fallback & ~h & (count <= 1), bad)
    if not np.all(np.stack(masks).sum(0) == 1):
        raise ValueError('Public status partition must be exhaustive and disjoint')
    return np.argmax(np.stack(masks), axis=0).astype(np.int8)


def point_admitted(gain, delay, retained, healthy_possible, edges):
    gain, delay = np.asarray(gain), np.asarray(delay, np.int64)
    if retained.shape[:-2] != gain.shape or retained.shape[-2] != 4:
        raise ValueError('Original per-robot four-delay cell grid required')
    if np.any((delay < 0) | (delay > 3)) or not np.isfinite(gain).all():
        raise ValueError('Finite point gain and supported delay required')
    index = np.broadcast_to(delay[..., None, None], (*gain.shape, 1, retained.shape[-1]))
    at_delay = np.take_along_axis(retained, index, axis=-2)[..., 0, :]
    cell = (gain[..., None] >= edges[:-1]) & (gain[..., None] <= edges[1:])
    faulty = (at_delay & cell).any(-1)
    healthy = np.asarray(healthy_possible, bool) & (gain == 1) & (delay == 0)
    return faulty | healthy


def summary(mask, arrays, admitted, gain_error, delay_wrong):
    n = int(mask.sum())
    if not n:
        return dict(robot_roots=0, squared_error_sum=0., predicted_variance_sum=0.)
    r = arrays['residual'][mask]
    variance = np.trace(arrays['predicted_covariance'], axis1=-2, axis2=-1)[mask]
    sse = float(np.square(r).sum())
    v = float(variance.sum())
    hit, mass = arrays['band_0.95_bin_overlap'][mask], arrays['band_0.95_expected_bin_joint'][mask]
    return dict(robot_roots=n, squared_error_sum=sse, predicted_variance_sum=v,
        squared_error_over_variance=sse/v if v else None, mean_force_residual_XY=r.mean(0).tolist(),
        bin_joint_coverage=float(hit.mean()), model_expected_bin_joint_mass=float(mass.mean()),
        selected_parameter_point_outside_public_union=int((mask & ~admitted).sum()),
        posthoc_selected_gain_MAE=float(gain_error[mask].mean()),
        posthoc_selected_delay_errors=int(delay_wrong[mask].sum()))
