"""Component replacement diagnostics; saturation and CBF need not preserve splitting."""

from dataclasses import replace

import torch

from scripts import evaluate_online_terminal as online
from tcfm_mappo.recovery import RecoveryConfig, RecoveryControl

MODES = ("policy", "stagnation_nominal", "stagnation_full", "stagnation_translation",
         "stagnation_relative", "stageB_full", "stageB_translation")
FAST = (4., 1., .5)
BALANCED = (2., 1., .5)


def decode(action, direction):
    a = action[..., :2].clamp(-1., 1.)
    normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    return (a[..., :1] * direction[:, None] + a[..., 1:] * normal[:, None]).clamp(-1., 1.)


def encode(force, direction):
    force = force.clamp(-1., 1.)
    normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    canonical = torch.stack(((force * direction[:, None]).sum(-1),
                             (force * normal[:, None]).sum(-1)), -1).clamp(-1., 1.)
    return torch.cat((canonical, torch.zeros((*canonical.shape[:-1], 4), device=force.device)), -1)


def compose(actor_world, pd_world, part):
    actor_mean = actor_world.mean(1, keepdim=True)
    pd_mean = pd_world.mean(1, keepdim=True)
    if part == "translation":
        return actor_world - actor_mean + pd_mean
    if part == "relative":
        return actor_mean + pd_world - pd_mean
    raise ValueError(part)


def nominal_action(s, gains):
    previous = online.RECOVERY
    online.RECOVERY = replace(previous, position_gain=gains[0], slot_gain=gains[1], damping=gains[2])
    try:
        return online.nominal_pd_action(s)
    finally:
        online.RECOVERY = previous


class Trigger:
    def __init__(self, mode, batch):
        if mode not in MODES + ("pd_fast", "pd_balanced"):
            raise ValueError(mode)
        self.mode = mode
        self.control = RecoveryControl(RecoveryConfig(mode="stagnation50", window=50, minimum_progress=.02), batch, "cpu")
        self.active = torch.zeros(batch, dtype=torch.bool)

    def decide(self, step, stage, distance):
        if self.mode.startswith("stagnation_"):
            return self.control.decide(step, stage, distance)
        trigger = ((stage >= 1) if self.mode.startswith("stageB_") else
                   torch.full_like(self.active, self.mode.startswith("pd_")))
        new = trigger & ~self.active
        self.active |= trigger
        return self.active.clone(), new


def select(mode, actor, pd, nominal, direction, active):
    actor_world, pd_world = decode(actor, direction), decode(pd, direction)
    if mode.endswith(("translation", "relative")):
        proposed = compose(actor_world, pd_world, mode.rsplit("_", 1)[-1])
        candidate = encode(proposed, direction)
    elif mode == "stagnation_nominal" or mode.startswith("pd_"):
        candidate, proposed = nominal, decode(nominal, direction)
    elif mode.endswith("full"):
        candidate, proposed = pd, pd_world
    else:
        candidate, proposed = actor, actor_world
    action = torch.where(active[:, None, None], candidate, actor)
    proposed = torch.where(active[:, None, None], proposed, actor_world)
    return action, proposed, actor_world, pd_world
