"""Standard delay/hold augmented maps and refresh-epoch ellipsoid bounds."""
import numpy as np
from scipy.linalg import solve_discrete_are, eigvalsh


def open_maps(gain, *, dt=.1, drag=.25, substeps=3):
    if not 0 < gain <= 1 or not 0 < dt or not 0 <= drag < 1 or substeps < 1:
        raise ValueError('Invalid plant parameters')
    retention = 1-drag
    displacement = dt*dt*(substeps+1)/(2*substeps)
    state = np.zeros((6, 6))
    state[0, 0], state[0, 1], state[1, 1] = 1., dt*retention, retention
    state[2, 3], state[3, 4] = 1., 1.
    delivered = np.zeros(6)
    delivered[0], delivered[1], delivered[5] = displacement, dt, 1.
    fresh = state.copy()
    fresh[:, 2] += gain*delivered
    held = state.copy()
    held[:, 5] += delivered
    sent = np.zeros((6, 1))
    sent[4, 0] = 1.
    return fresh, held, sent, delivered


def feedback(nominal_gain, control_weight):
    fresh, _, sent, _ = open_maps(nominal_gain)
    q = np.diag([1., .1, 1e-6, 1e-6, 1e-6, 1e-6])
    p = solve_discrete_are(fresh, sent, q, np.array([[control_weight]]))
    k = np.linalg.solve(np.array([[control_weight]])+sent.T@p@sent, sent.T@p@fresh)[0]
    assert k[5] == 0., 'Unobserved cache must not enter feedback'
    return k


def closed_maps(gain, k):
    fresh, held, sent, noise = open_maps(gain)
    k = np.asarray(k, dtype=float)
    if k.shape != (6,) or not np.isfinite(k).all() or k[5] != 0:
        raise ValueError('Feedback must exclude unobserved cached force')
    return fresh-sent@k[None], held-sent@k[None], noise


def macro_maps(gain_box, k, max_holds=6):
    lower, upper = gain_box
    if not 0 < lower <= upper <= 1 or max_holds < 0:
        raise ValueError('Invalid gain box or hold count')
    _, held, noise = closed_maps(lower, k)
    matrices = []
    for gain in (lower, upper):
        fresh, _, _ = closed_maps(gain, k)
        for age in range(max_holds+1):
            matrices.append(fresh@np.linalg.matrix_power(held, age))
    return matrices, held, noise


def contraction(p, matrices):
    p = (np.asarray(p, dtype=float)+np.asarray(p, dtype=float).T)/2
    if not np.isfinite(p).all() or np.linalg.eigvalsh(p)[0] <= 0:
        raise ValueError('Positive definite finite shape required')
    rates = [float(np.sqrt(max(0., eigvalsh(matrix.T@p@matrix, p)[-1]))) for matrix in matrices]
    return max(rates), rates


def support(shape_inverse, row, radius):
    row = np.asarray(row, dtype=float)
    return float(radius*np.sqrt(max(0., row@shape_inverse@row)))


def assess(p, gain_box, k, noise_bound, max_holds=6):
    matrices, held, noise = macro_maps(gain_box, k, max_holds)
    rate, rates = contraction(p, matrices)
    if rate >= 1:
        return dict(contracting=False, worst_rate=rate, macro_rates=rates)
    inverse = np.linalg.inv(p)
    radius = noise_bound*np.sqrt(noise@p@noise)/(1-rate)
    phases = []
    maximum_position = maximum_speed = maximum_command = maximum_force = 0.
    for age in range(max_holds+1):
        phase = np.linalg.matrix_power(held, age)
        phase_inverse = phase@inverse@phase.T
        position = support(phase_inverse, np.eye(6)[0], radius)
        speed = support(phase_inverse, np.eye(6)[1], radius)
        command = support(phase_inverse, k, radius)
        force = gain_box[1]*support(phase_inverse, np.eye(6)[2], radius)+noise_bound
        # All intermediate native positions/speeds for either permitted mode.
        subpositions, subspeeds = [], []
        modes = [(gain, False) for gain in gain_box]
        if age < max_holds:
            modes.append((0., True))
        for gain, hold in modes:
            delivered = np.eye(6)[5] if hold else gain*np.eye(6)[2]
            for substep in range(1, 4):
                vrow = .75*np.eye(6)[1]+substep/30*delivered
                prow = np.eye(6)[0]+substep/30*.75*np.eye(6)[1]+substep*(substep+1)/1800*delivered
                amplitude = 0. if hold else noise_bound
                subpositions.append(support(phase_inverse, prow, radius)+substep*(substep+1)/1800*amplitude)
                subspeeds.append(support(phase_inverse, vrow, radius)+substep/30*amplitude)
        maximum_position = max(maximum_position, position, *subpositions)
        maximum_speed = max(maximum_speed, speed, *subspeeds)
        maximum_command = max(maximum_command, command)
        maximum_force = max(maximum_force, force)
        phases.append(dict(age=age, position_support=position, speed_support=speed,
            command_support=command, fresh_force_support=force,
            substep_position_support=max(subpositions), substep_speed_support=max(subspeeds)))
    return dict(contracting=True, worst_rate=rate, macro_rates=rates,
        refresh_radius=float(radius), maximum_position_support=maximum_position,
        maximum_axis_speed=maximum_speed, maximum_command=maximum_command,
        maximum_fresh_force=maximum_force, phases=phases,
        input_bound_passed=maximum_command <= 1.,
        force_unclipped_passed=maximum_force <= 1.,
        speed_model_passed=bool(maximum_speed <= .8/np.sqrt(2)),
        linear_contract_admissible=bool(maximum_command <= 1. and maximum_force <= 1. and maximum_speed <= .8/np.sqrt(2)),
        phase_label_required=True, full_terminal_safety_certificate=False)
