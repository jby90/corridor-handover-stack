"""Finite-sample engineering command governor, not a CBF certificate."""
import math


def govern_twists(team, commands, *, margin=.27, horizon=.8, dt=.05):
    if len(team) != len(commands) or len(team) < 2 or min(margin,horizon,dt) <= 0:
        raise ValueError("invalid joint guard input")
    initial = {(i,j):math.hypot(team[i]["x"]-team[j]["x"],team[i]["y"]-team[j]["y"])
               for i in range(len(team)) for j in range(i)}
    for scale in (1.,.75,.5,.25,0.):
        poses = [[p["x"],p["y"],p["yaw"]] for p in team]
        accepted, minimum = True, min(initial.values())
        for step in range(1,math.ceil(horizon/dt)+1):
            for i, (p,c) in enumerate(zip(team,commands)):
                # Include an assumed .15 s velocity transition; this is a model,
                # not a measured worst-case braking bound.
                blend = min(1.,step*dt/.15)
                measured = p["vx"]*math.cos(p["yaw"])+p["vy"]*math.sin(p["yaw"])
                v = measured*(1-blend)+c["linear"]*scale*blend
                w = p["omega"]*(1-blend)+c["angular"]*blend
                poses[i][0] += dt*v*math.cos(poses[i][2])
                poses[i][1] += dt*v*math.sin(poses[i][2])
                poses[i][2] += dt*w
            for (i,j),current in initial.items():
                distance = math.dist(poses[i][:2],poses[j][:2])
                minimum = min(minimum,distance)
                if distance < min(margin,current-.001):
                    accepted = False
        if accepted:
            break
    result = [dict(c,linear=c["linear"]*scale,guard_scale=scale,
                   guard_predicted_minimum=minimum,guard_model_feasible=accepted) for c in commands]
    return result
