"""Experimental terminal speed arbitration with the existing predictor.

Preserves target angular commands when local speed reductions are feasible.
No continuous-time safety or convergence guarantee is claimed.
"""
import itertools
import math

from .wall_twist_guard import govern_wall_twists, point_box_distance, predict_wall_clearance


def govern_terminal_heading(team, commands, wall_frames, **settings):
    baseline = govern_wall_twists(team, commands, wall_frames, **settings)
    if not all(c.get('terminal_capture', False) for c in commands):
        return baseline
    if not any(c['wall_guard_active'] for c in baseline):
        return baseline
    floor = settings.get('pair_distance_floor')
    if floor is None or len(team) < 2:
        return baseline
    physics = {key: settings[key] for key in (
        'robot_radius', 'dt', 'max_acceleration', 'max_angular_acceleration')}
    original_clearance, original_record = predict_wall_clearance(team, commands, wall_frames, **physics)
    pair = original_record['minimum_pair']
    required_pair = min(floor, min(math.dist((a['x'], a['y']), (b['x'], b['y']))
        for a, b in itertools.combinations(team, 2)))
    required_wall = min(settings.get('clearance_floor', 0.), min(
        point_box_distance((r['x'], r['y']), wall) - settings['robot_radius']
        for r in team for wall in wall_frames[0]))
    tolerance = settings.get('numerical_tolerance', 1e-9)
    best = None
    feasible_count = 0
    for scales in itertools.product((1., .5, .25, 0.), repeat=2):
        candidate = [dict(c) for c in commands]
        for index, scale in zip(pair, scales):
            candidate[index]['linear'] *= scale
        clearance, record = predict_wall_clearance(team, candidate, wall_frames, **physics)
        if clearance < required_wall - tolerance or record['minimum_pair_distance_m'] < required_pair - tolerance:
            continue
        feasible_count += 1
        # Minimize command change; fixed enumeration makes ties deterministic.
        deviation = sum((a['linear'] - b['linear']) ** 2 for a, b in zip(candidate, commands))
        if best is None or deviation < best[0]:
            best = (deviation, candidate, clearance, record, scales)
    if best is None:
        return baseline
    _, candidate, clearance, record, scales = best
    result = []
    for index, (old, chosen, original) in enumerate(zip(baseline, candidate, commands)):
        command = dict(old)
        # Do not retain escape provenance for a different executed command.
        command.update(chosen)
        command.update(
            wall_guard_mode='terminal_heading_yield', wall_guard_active=True,
            wall_guard_scale=scales[pair.index(index)] if index in pair else 1.,
            wall_guard_original_linear=original['linear'],
            wall_guard_original_angular=original['angular'],
            wall_guard_feasible=True, wall_guard_robust_buffer_satisfied=True,
            wall_guard_predicted_clearance_m=clearance,
            wall_guard_unguarded_clearance_m=original_clearance,
            wall_guard_original_unguarded_clearance_m=original_clearance,
            wall_guard_predicted_pair_distance_m=record['minimum_pair_distance_m'],
            wall_guard_effective_pair_floor_m=required_pair,
            wall_guard_limiting_pair=record['minimum_pair'],
            wall_guard_limiting_pair_step=record['minimum_pair_step'],
            wall_guard_limiting_robot=record['robot'], wall_guard_limiting_wall=record['wall'],
            wall_guard_limiting_step=record['step'], wall_guard_pair_escape_pair=None,
            wall_guard_pair_candidates=[], wall_guard_tangent_sign=None,
            wall_guard_tangent_candidates=[], terminal_heading_candidate_pair=pair,
            terminal_heading_candidate_scales=list(scales),
            terminal_heading_feasible_candidates=feasible_count,
            terminal_heading_previous_mode=old['wall_guard_mode'],
        )
        result.append(command)
    return result
