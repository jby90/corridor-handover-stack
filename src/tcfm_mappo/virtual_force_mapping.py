"""Free-space virtual plant for force interfaces, not real robot dynamics."""
import math


def virtual_force_step(velocity, force, *, dt=.1, mass=1., drag=.25,
                       substeps=3, max_speed=.8):
    """Integrate a constant world force with the nominal VMAS update order.

    Omits contacts, friction and actuator faults. Mass is the virtual training
    mass, not TurtleBot mass. Returns virtual velocity and displacement.
    """
    values = (*velocity, *force, dt, mass, drag, max_speed)
    if len(velocity) != 2 or len(force) != 2 or not all(math.isfinite(v) for v in values):
        raise ValueError("finite planar inputs required")
    if min(dt, mass, max_speed) <= 0 or not 0 <= drag <= 1:
        raise ValueError("invalid virtual dynamics")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("positive integer substeps required")
    vx, vy = (v*(1-drag) for v in velocity)
    px = py = 0.
    h = dt/substeps
    for _ in range(substeps):
        vx, vy = vx+h*force[0]/mass, vy+h*force[1]/mass
        scale = min(1., max_speed/max(math.hypot(vx, vy), 1e-12))
        vx, vy = vx*scale, vy*scale
        px, py = px+h*vx, py+h*vy
    return dict(velocity=(vx, vy), displacement=(px, py))
