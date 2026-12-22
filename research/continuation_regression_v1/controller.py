"""Audited finite command-plan renewal; not an invariant backup controller."""

from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = HERE.parent / "hold_memory_support_v1"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(PREVIOUS))
from channel_observer import fleet_observer
from contract import FiniteCommandContract
from filter import Robot
from physical_projection import project_physical
from run_adaptive_probe import gain_breakpoints
from tcfm_mappo.joint_queue_execution import measured_future_walls
from vmas.simulator.utils import LINE_MIN_DIST


class PlanLedger:
    def __init__(self):
        self.contract = None
        self.last_step = None

    def install(self, step, centers, radii):
        if self.last_step is not None and step != self.last_step + 1:
            raise ValueError("Install only at the next unconsumed physical step")
        self.contract = FiniteCommandContract(step, centers, radii)

    def consume(self, step, proposed):
        if self.last_step is not None and step != self.last_step + 1:
            raise ValueError("Nonsequential physical execution")
        self.last_step = step
        if self.contract is None or step >= self.contract.expiry:
            return np.asarray(proposed).copy(), dict(covered_by_command_tube=False,
                expired=self.contract is not None, maximum_change=0.)
        command, meta = self.contract.consume(step, proposed)
        return command, dict(covered_by_command_tube=True, expired=False, **meta)


def prepare_robots(env, episode, observer, calibration):
    scenario = env.scenario
    robots = []
    for i, agent in enumerate(env.agents):
        observed = observer["robots"][i]
        history = np.array([past[episode, i].numpy() for past in scenario.heterogeneous_channel.command_history])
        if observed["healthy_only_after_budget"]:
            gains, delays, noise, holds = (1.,), (0,), 0., 0
        else:
            modes = observed["faulty_modes"]
            lower, upper = min(m["lower"] for m in modes), max(m["upper"] for m in modes)
            delays = {m["delay"] for m in modes}
            if observed["healthy_possible"]:
                lower, upper = min(lower, 1.), max(upper, 1.)
                delays.add(0)
            noise, holds = calibration["noise_bound"], calibration["max_holds"]
            gains, delays = gain_breakpoints(lower, upper, history, noise), tuple(sorted(delays))
        robots.append(Robot(agent.state.pos[episode].numpy().astype(float),
            agent.state.vel[episode].numpy().astype(float), history,
            scenario.heterogeneous_channel.previous_delivered[episode, i].numpy().astype(float),
            gains, delays, agent.mass, agent.drag if agent.drag is not None else scenario.world._drag,
            noise, max_holds=holds, initial_age=0))
    return robots


class RenewalAdapter:
    def __init__(self, env, episode, start_step, mode, config, calibration, past_sent, past_delivered, renew_every):
        self.env, self.episode, self.start_step = env, episode, start_step
        self.mode, self.config, self.calibration = mode, config, calibration
        self.renew_every = renew_every
        self.real_apply = env.scenario.heterogeneous_channel.apply
        self.sent = [np.array(x, copy=True) for x in past_sent]
        self.delivered = [np.array(x, copy=True) for x in past_delivered]
        if len(self.sent) != start_step or len(self.delivered) != start_step:
            raise ValueError("Causal history length mismatch")
        self.ledger, self.trace, self.local_step = PlanLedger(), [], 0

    def __call__(self, intended):
        step = self.start_step + self.local_step
        ep, scenario = self.episode, self.env.scenario
        proposed = intended[ep].numpy().astype(float).copy()
        renewal = self.local_step == 0 or (self.renew_every is not None and self.local_step % self.renew_every == 0)
        result = None
        if renewal:
            started = time.perf_counter()
            observer = fleet_observer(np.array(self.sent), np.array(self.delivered), step,
                window=self.config["observer_window"], gains=(.4, 1.), delays=(0, 1, 2, 3),
                noise=self.calibration["noise_bound"], max_holds=self.calibration["max_holds"], max_faults=2)
            if not observer["consistent"]:
                result = dict(accepted=False, status="observer_inconsistent")
            else:
                robots = prepare_robots(self.env, ep, observer, self.calibration)
                gains, delays = scenario._compensation_parameters()
                horizon = self.config["forecast_horizon"]
                reference = np.tile(proposed[None], (horizon, 1, 1))
                radii = np.full_like(reference, self.config["future_radius"])
                radii[0] = 0.
                result = project_physical(robots, reference, radii, gains[ep].numpy(), delays[ep].numpy(),
                    measured_future_walls(scenario, ep, horizon), scenario.agent_radius, LINE_MIN_DIST,
                    [a.max_speed for a in self.env.agents], mode=self.mode, dt=float(scenario.world.dt),
                    substeps=scenario.world._substeps, clearance=self.config["clearance"])
                if result["accepted"]:
                    self.ledger.install(step, np.array(result.pop("plan")), radii)
            result["seconds"] = time.perf_counter() - started
        command, meta = self.ledger.consume(step, proposed)
        # The parent retains this SAME tensor for logs and next-step identification.
        intended[ep].copy_(torch.as_tensor(command, dtype=intended.dtype, device=intended.device))
        delivered, diagnostics = self.real_apply(intended)
        self.sent.append(intended[ep].numpy().copy())
        self.delivered.append(delivered[ep].numpy().copy())
        self.trace.append(dict(step=step, renewal=result, reused_old_tube=bool(meta["covered_by_command_tube"] and not (result and result["accepted"])),
            tube_expiry=self.ledger.contract.expiry if self.ledger.contract else None,
            squared_command_edit=float(np.sum((command-proposed)**2)), **meta))
        self.local_step += 1
        return delivered, diagnostics


def assert_transmitted_bookkeeping(scenario):
    sent = scenario.heterogeneous_channel.command_history[-1]
    for recorded in (scenario.post_cbf_intended_force, scenario._previous_estimation_command,
                     scenario.heterogeneous_trace[-1]["intended"], scenario.lead_compensation_trace[-1]["command"]):
        if not torch.equal(sent, recorded):
            raise RuntimeError("Transmitted command differs from parent log/identifier")
