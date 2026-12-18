"""Predictive wall-clearance governor for differential-drive execution.

This is an implementation guard, not a learned policy or a CBF certificate. It
checks the physical circular envelope against recorded or scheduled wall boxes
after the virtual force stack has been mapped to bounded twist commands.
"""

from __future__ import annotations

import math


def point_box_distance(point, wall):
    """Euclidean distance from a point to an oriented rectangular wall."""
    dx = float(point[0]) - float(wall["x"])
    dy = float(point[1]) - float(wall["y"])
    yaw = float(wall["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    local_x = c * dx + s * dy
    local_y = -s * dx + c * dy
    outside_x = max(abs(local_x) - float(wall["length"]) / 2.0, 0.0)
    outside_y = max(abs(local_y) - float(wall["width"]) / 2.0, 0.0)
    return math.hypot(outside_x, outside_y)


def point_box_outward_normal(point,wall):
    """Outward unit normal of the closest point on an oriented box."""
    dx=float(point[0])-float(wall["x"])
    dy=float(point[1])-float(wall["y"])
    yaw=float(wall["yaw"])
    c,s=math.cos(yaw),math.sin(yaw)
    local_x=c*dx+s*dy
    local_y=-s*dx+c*dy
    hx,hy=float(wall["length"])/2.0,float(wall["width"])/2.0
    closest_x=max(-hx,min(hx,local_x))
    closest_y=max(-hy,min(hy,local_y))
    normal_x,normal_y=local_x-closest_x,local_y-closest_y
    norm=math.hypot(normal_x,normal_y)
    if norm<=1e-12:
        x_gap,y_gap=hx-abs(local_x),hy-abs(local_y)
        if x_gap<=y_gap:
            normal_x,normal_y=math.copysign(1.0,local_x or 1.0),0.0
        else:
            normal_x,normal_y=0.0,math.copysign(1.0,local_y or 1.0)
    else:
        normal_x,normal_y=normal_x/norm,normal_y/norm
    return c*normal_x-s*normal_y,s*normal_x+c*normal_y


def _approach(value, target, maximum_change):
    return max(value - maximum_change, min(value + maximum_change, target))


def _minimum_pair(poses):
    candidates = [
        (math.dist(poses[left][:2], poses[right][:2]), (left, right))
        for left in range(len(poses)) for right in range(left)
    ]
    return min(candidates, default=(math.inf, None))


def predict_wall_clearance(
    team,
    commands,
    wall_frames,
    *,
    robot_radius,
    dt,
    max_acceleration,
    max_angular_acceleration,
    linear_scale=1.0,
):
    """Return minimum signed circle-to-wall clearance over a command horizon."""
    if len(team) != len(commands) or not team or len(wall_frames) < 2:
        raise ValueError("team, commands and at least two wall frames are required")
    if min(robot_radius, dt, max_acceleration, max_angular_acceleration) <= 0.0:
        raise ValueError("positive physical parameters are required")
    if not 0.0 <= linear_scale <= 1.0:
        raise ValueError("linear_scale must be in [0, 1]")
    poses = []
    for state in team:
        yaw = float(state["yaw"])
        speed = float(state["vx"]) * math.cos(yaw) + float(state["vy"]) * math.sin(yaw)
        poses.append([float(state["x"]), float(state["y"]), yaw, speed, float(state["omega"])])
    minimum = math.inf
    minimum_record = None
    minimum_pair_distance, minimum_pair = _minimum_pair(poses)
    minimum_pair_step = 0
    for robot_index,pose in enumerate(poses):
        for wall in wall_frames[0]:
            clearance=point_box_distance(pose[:2],wall)-robot_radius
            if clearance<minimum:
                minimum=clearance
                minimum_record={"step":0,"robot":robot_index,"wall":wall.get("name"),
                                "clearance":clearance}
    assert minimum_record is not None
    for step, walls in enumerate(wall_frames[1:], start=1):
        for index, (pose, command) in enumerate(zip(poses, commands)):
            pose[3] = _approach(
                pose[3], float(command["linear"]) * linear_scale, max_acceleration * dt
            )
            pose[4] = _approach(
                pose[4], float(command["angular"]), max_angular_acceleration * dt
            )
            midpoint_yaw = pose[2] + 0.5 * pose[4] * dt
            pose[0] += pose[3] * math.cos(midpoint_yaw) * dt
            pose[1] += pose[3] * math.sin(midpoint_yaw) * dt
            pose[2] += pose[4] * dt
            for wall in walls:
                clearance = point_box_distance(pose[:2], wall) - robot_radius
                if clearance < minimum:
                    minimum = clearance
                    minimum_record = {
                        "step": step,
                        "robot": index,
                        "wall": wall.get("name"),
                        "clearance": clearance,
                    }
        step_pair_distance, step_pair = _minimum_pair(poses)
        if step_pair_distance < minimum_pair_distance:
            minimum_pair_distance = step_pair_distance
            minimum_pair = step_pair
            minimum_pair_step = step
    minimum_record["minimum_pair_distance_m"]=minimum_pair_distance
    minimum_record["minimum_pair"] = list(minimum_pair) if minimum_pair is not None else None
    minimum_record["minimum_pair_step"] = minimum_pair_step
    return minimum, minimum_record


def govern_wall_twists(
    team,
    commands,
    wall_frames,
    *,
    robot_radius,
    dt,
    max_acceleration,
    max_angular_acceleration,
    clearance_floor=0.0,
    bisection_steps=12,
    escape_targets=None,
    max_linear=None,
    max_angular=None,
    heading_gain=None,
    numerical_tolerance=1e-9,
    pair_distance_floor=None,
    hard_pair_distance_floor=None,
    minimum_progress_scale=0.05,
):
    """Apply a predictive wall/pair guard with local liveness recovery."""
    if (clearance_floor < 0.0 or bisection_steps < 1 or numerical_tolerance < 0.0
            or pair_distance_floor is not None and pair_distance_floor <= 0.0
            or hard_pair_distance_floor is not None and hard_pair_distance_floor <= 0.0
            or not 0.0 <= minimum_progress_scale <= 1.0
            or hard_pair_distance_floor is not None and pair_distance_floor is None
            or hard_pair_distance_floor is not None
            and hard_pair_distance_floor > pair_distance_floor):
        raise ValueError("invalid governor settings")

    def evaluate(candidate_commands, scale):
        return predict_wall_clearance(
            team,
            candidate_commands,
            wall_frames,
            robot_radius=robot_radius,
            dt=dt,
            max_acceleration=max_acceleration,
            max_angular_acceleration=max_angular_acceleration,
            linear_scale=scale,
        )

    current_clearance = min(
        point_box_distance((state["x"],state["y"]),wall)-robot_radius
        for state in team for wall in wall_frames[0]
    )
    effective_floor = min(clearance_floor,current_clearance)
    current_pair_distance=min(
        (math.dist((team[left]["x"],team[left]["y"]),(team[right]["x"],team[right]["y"]))
         for left in range(len(team)) for right in range(left)),default=math.inf)
    effective_pair_floor=(min(float(pair_distance_floor),current_pair_distance)
                          if pair_distance_floor is not None else -math.inf)
    hard_pair_floor = (float(hard_pair_distance_floor)
                       if hard_pair_distance_floor is not None else pair_distance_floor)
    effective_hard_pair_floor=(min(float(hard_pair_floor),current_pair_distance)
                               if hard_pair_floor is not None else -math.inf)

    def acceptable(value,record,required_pair_floor):
        return (value>=effective_floor-numerical_tolerance and
                record["minimum_pair_distance_m"]>=required_pair_floor-numerical_tolerance)

    def solve(candidate_commands, required_pair_floor=effective_pair_floor):
        unguarded, unguarded_record = evaluate(candidate_commands, 1.0)
        if acceptable(unguarded,unguarded_record,required_pair_floor):
            return 1.0, unguarded, unguarded_record, True, unguarded, unguarded_record
        stopped, stopped_record = evaluate(candidate_commands, 0.0)
        if not acceptable(stopped,stopped_record,required_pair_floor):
            return 0.0, stopped, stopped_record, False, unguarded, unguarded_record
        low, high = 0.0, 1.0
        minimum, record = stopped, stopped_record
        for _ in range(bisection_steps):
            candidate = (low + high) / 2.0
            value, candidate_record = evaluate(candidate_commands, candidate)
            if acceptable(value,candidate_record,required_pair_floor):
                low, minimum, record = candidate, value, candidate_record
            else:
                high = candidate
        return low, minimum, record, True, unguarded, unguarded_record

    selected_commands = [dict(command) for command in commands]
    scale, minimum, record, feasible, unguarded, unguarded_record = solve(selected_commands)
    original_unguarded = unguarded
    mode, tangent_sign, tangent_diagnostics = "scaled", None, []
    pair_escape_pair, pair_diagnostics = None, []
    selected_pair_floor = effective_pair_floor
    tangent_enabled = all(value is not None for value in (
        escape_targets, max_linear, max_angular, heading_gain
    ))
    if unguarded < clearance_floor and tangent_enabled and unguarded_record["robot"] is not None:
        robot_index = unguarded_record["robot"]
        wall_index = min(unguarded_record["step"], len(wall_frames) - 1)
        limiting_wall = next(
            wall for wall in wall_frames[wall_index]
            if wall.get("name") == unguarded_record["wall"]
        )
        robot = team[robot_index]
        target = escape_targets[robot_index]
        target_dx, target_dy = float(target[0])-float(robot["x"]), float(target[1])-float(robot["y"])
        target_norm = max(math.hypot(target_dx,target_dy),1e-12)
        best = None
        outward=point_box_outward_normal((robot["x"],robot["y"]),limiting_wall)
        normal_yaw=math.atan2(outward[1],outward[0])
        for sign in (-1.0,1.0):
            tangent_yaw = normal_yaw + sign*math.pi/2
            alignment = (math.cos(tangent_yaw)*target_dx + math.sin(tangent_yaw)*target_dy)/target_norm
            error = (tangent_yaw-float(robot["yaw"])+math.pi)%(2*math.pi)-math.pi
            drive_sign = 1.0
            if abs(error) > math.pi/2:
                drive_sign = -1.0
                error -= math.copysign(math.pi,error)
            tangent_commands=[dict(command) for command in commands]
            tangent_commands[robot_index]["linear"] = drive_sign*float(max_linear)*max(0.0,math.cos(error))
            tangent_commands[robot_index]["angular"] = max(-float(max_angular),
                min(float(max_angular),float(heading_gain)*error))
            candidate = solve(tangent_commands)
            tangent_diagnostics.append(dict(sign=sign,alignment=alignment,scale=candidate[0],
                minimum_clearance_m=candidate[1],feasible=candidate[3],
                unguarded_clearance_m=candidate[4]))
            candidate_rank=(candidate[3],candidate[0],alignment)
            if best is None or candidate_rank>best[0]:
                best=(candidate_rank,sign,tangent_commands,candidate)
        assert best is not None
        tangent_scale,tangent_minimum,tangent_record,tangent_feasible,tangent_unguarded,_=best[3]
        resolution=1.0/(2**bisection_steps)
        if tangent_feasible and tangent_scale>scale+resolution:
            selected_commands=best[2]
            scale,minimum,record,feasible=tangent_scale,tangent_minimum,tangent_record,tangent_feasible
            mode,tangent_sign="tangent_escape",best[1]
            unguarded=tangent_unguarded
    pair_enabled = pair_distance_floor is not None and all(
        value is not None for value in (max_linear, max_angular, heading_gain)
    )
    pair_commands = None
    pair_record = unguarded_record
    if pair_enabled and (
        pair_record["minimum_pair_distance_m"] < effective_pair_floor - numerical_tolerance
        or not feasible or scale < minimum_progress_scale
    ):
        pair = pair_record.get("minimum_pair")
        if pair is not None:
            pair_commands = [dict(command) for command in selected_commands]
            left, right = pair
            for index, other in ((left, right), (right, left)):
                dx = float(team[index]["x"]) - float(team[other]["x"])
                dy = float(team[index]["y"]) - float(team[other]["y"])
                desired_yaw = math.atan2(dy, dx)
                error = (desired_yaw-float(team[index]["yaw"])+math.pi)%(2*math.pi)-math.pi
                drive_sign = 1.0
                if abs(error) > math.pi/2:
                    drive_sign = -1.0
                    error -= math.copysign(math.pi,error)
                pair_commands[index]["linear"] = drive_sign*float(max_linear)*max(0.0,math.cos(error))
                pair_commands[index]["angular"] = max(
                    -float(max_angular), min(float(max_angular), float(heading_gain)*error)
                )
            candidate = solve(pair_commands)
            pair_diagnostics.append(dict(
                pair=list(pair), requirement="robust_buffer", scale=candidate[0],
                minimum_clearance_m=candidate[1],
                minimum_pair_distance_m=candidate[2]["minimum_pair_distance_m"],
                feasible=candidate[3],
            ))
            current_rank = (feasible, scale, record["minimum_pair_distance_m"])
            candidate_rank = (candidate[3], candidate[0], candidate[2]["minimum_pair_distance_m"])
            if candidate_rank > current_rank:
                selected_commands = pair_commands
                scale, minimum, record, feasible, unguarded, _ = candidate
                mode, pair_escape_pair = "pair_escape", list(pair)

    if (not feasible or scale < minimum_progress_scale) and (
        effective_hard_pair_floor < effective_pair_floor - numerical_tolerance
    ):
        hard_candidates = [("hard_floor_fallback", selected_commands)]
        if pair_commands is not None:
            hard_candidates.append(("hard_floor_pair_escape", pair_commands))
        best_hard = None
        for candidate_mode, candidate_commands in hard_candidates:
            candidate = solve(candidate_commands, effective_hard_pair_floor)
            pair_diagnostics.append(dict(
                pair=pair_escape_pair or candidate[2].get("minimum_pair"),
                requirement="hard_floor", mode=candidate_mode, scale=candidate[0],
                minimum_clearance_m=candidate[1],
                minimum_pair_distance_m=candidate[2]["minimum_pair_distance_m"],
                feasible=candidate[3],
            ))
            rank = (candidate[3], candidate[0], candidate[2]["minimum_pair_distance_m"], candidate[1])
            if best_hard is None or rank > best_hard[0]:
                best_hard = (rank, candidate_mode, candidate_commands, candidate)
        if best_hard is not None and best_hard[3][3]:
            _, mode, selected_commands, candidate = best_hard
            scale, minimum, record, feasible, unguarded, _ = candidate
            selected_pair_floor = effective_hard_pair_floor
            pair_escape_pair = record.get("minimum_pair")
    robust_buffer_satisfied = (
        record["minimum_pair_distance_m"] >= effective_pair_floor - numerical_tolerance
    )
    guarded = [
        dict(
            command,
            linear=float(command["linear"]) * scale,
            wall_guard_original_linear=float(original["linear"]),
            wall_guard_original_angular=float(original["angular"]),
            wall_guard_scale=scale,
            wall_guard_active=scale < 1.0 or mode != "scaled",
            wall_guard_feasible=feasible,
            wall_guard_predicted_clearance_m=minimum,
            wall_guard_current_clearance_m=current_clearance,
            wall_guard_effective_floor_m=effective_floor,
            wall_guard_numerical_tolerance_m=numerical_tolerance,
            wall_guard_current_pair_distance_m=current_pair_distance,
            wall_guard_effective_pair_floor_m=selected_pair_floor,
            wall_guard_robust_pair_floor_m=effective_pair_floor,
            wall_guard_hard_pair_floor_m=effective_hard_pair_floor,
            wall_guard_robust_buffer_satisfied=robust_buffer_satisfied,
            wall_guard_predicted_pair_distance_m=record["minimum_pair_distance_m"],
            wall_guard_limiting_pair=record.get("minimum_pair"),
            wall_guard_limiting_pair_step=record.get("minimum_pair_step"),
            wall_guard_unguarded_clearance_m=unguarded,
            wall_guard_original_unguarded_clearance_m=original_unguarded,
            wall_guard_limiting_robot=record["robot"],
            wall_guard_limiting_wall=record["wall"],
            wall_guard_limiting_step=record["step"],
            wall_guard_mode=mode,
            wall_guard_tangent_sign=tangent_sign,
            wall_guard_tangent_candidates=tangent_diagnostics,
            wall_guard_pair_escape_pair=pair_escape_pair,
            wall_guard_pair_candidates=pair_diagnostics,
        )
        for command,original in zip(selected_commands,commands)
    ]
    return guarded
