"""Causal finite-window set-membership observer with a fleet fault budget.

Exact delivered-force telemetry is assumed. This is not a robot state observer.
Set emptiness is exposed; no silent confidence reset or fitted noise shrinkage.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mode:
    delay: int
    age: int
    lower: float
    upper: float


def gain_interval(command, delivered, lower, upper, noise, tolerance=1e-7):
    """Preimage of a clipped noisy scalar-gain refresh under exact telemetry.

    Coordinatewise delivery is clip(g*command+noise, -1, 1). The tolerance is
    numerical allowance, not a proved sensor-error model.
    """
    for u, f in zip(command, delivered):
        if abs(f) > 1+tolerance:
            return None
        minimum = -np.inf if f <= -1+tolerance else f-noise-tolerance
        maximum = np.inf if f >= 1-tolerance else f+noise+tolerance
        if abs(u) < 1e-15:
            if minimum > 0 or maximum < 0:
                return None
        elif u > 0:
            lower, upper = max(lower, minimum/u), min(upper, maximum/u)
        else:
            lower, upper = max(lower, maximum/u), min(upper, minimum/u)
        if lower > upper:
            return None
    return float(lower), float(upper)


def merge_modes(modes):
    merged=[]
    for key in sorted({(m.delay,m.age) for m in modes}):
        intervals=sorted((m.lower,m.upper) for m in modes if (m.delay,m.age)==key)
        lo,hi=intervals[0]
        for a,b in intervals[1:]:
            if a <= hi:
                hi=max(hi,b)
            else:
                merged.append(Mode(*key,lo,hi)); lo,hi=a,b
        merged.append(Mode(*key,lo,hi))
    return merged


def observe_robot(sent, delivered, stop, *, window=16, gains=(.4,1.), delays=(0,1,2,3),
                  noise=.12, max_holds=2, tolerance=1e-7):
    """Consume only timestamps < stop, using history before the window for delay."""
    if stop < 1 or stop > len(sent) or stop > len(delivered) or window < 1:
        raise ValueError("Invalid causal window")
    if gains[0] <= 0 or gains[1] < gains[0] or noise < 0 or max_holds < 0:
        raise ValueError("Invalid uncertainty assumptions")
    start=max(0,stop-window)
    # Unknown age at the left boundary; at the episode origin it is zero.
    ages=range(max_holds+1) if start else (0,)
    modes=[Mode(d,a,*gains) for d in delays for a in ages]
    healthy=True
    for t in range(start,stop):
        if not np.isfinite(sent[t]).all() or not np.isfinite(delivered[t]).all():
            raise ValueError("Nonfinite telemetry")
        healthy &= bool(np.all(np.abs(delivered[t]-np.clip(sent[t],-1,1)) <= tolerance))
        previous=delivered[t-1] if t else np.zeros_like(delivered[t])
        next_modes=[]
        for mode in modes:
            if mode.age < max_holds and np.all(np.abs(delivered[t]-previous) <= tolerance):
                next_modes.append(Mode(mode.delay,mode.age+1,mode.lower,mode.upper))
            command=sent[t-mode.delay] if t-mode.delay >= 0 else np.zeros_like(sent[t])
            interval=gain_interval(command,delivered[t],mode.lower,mode.upper,noise,tolerance)
            if interval is not None:
                next_modes.append(Mode(mode.delay,0,*interval))
        modes=merge_modes(next_modes)
    return dict(start=start, stop_exclusive=stop, healthy_possible=healthy,
                faulty_modes=[m.__dict__ for m in modes], inconsistent=not healthy and not modes)


def fleet_observer(sent, delivered, stop, *, max_faults=2, **kwargs):
    """A cardinality prior couples identities; it is NOT learned from the data."""
    if sent.shape != delivered.shape or sent.ndim != 3 or sent.shape[-1] != 2:
        raise ValueError("Expected [time, robots, 2] telemetry")
    robots=[observe_robot(sent[:,i],delivered[:,i],stop,**kwargs) for i in range(sent.shape[1])]
    required=[i for i,r in enumerate(robots) if not r["healthy_possible"]]
    consistent=not any(r["inconsistent"] for r in robots) and len(required)<=max_faults
    for i,r in enumerate(robots):
        r["fault_required"]=i in required
        r["fault_allowed_by_budget"]=bool(r["faulty_modes"] and (i in required or len(required)<max_faults)) if consistent else None
        r["healthy_only_after_budget"]=bool(r["healthy_possible"] and not r["fault_allowed_by_budget"]) if consistent else None
    return dict(consistent=consistent, required_faults=required, max_faults=max_faults,
                status="consistent_finite_window" if consistent else "assumptions_or_telemetry_inconsistent",robots=robots)
