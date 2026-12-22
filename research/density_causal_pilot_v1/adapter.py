"""Measured-state warning and finite-plan renewal; synchronous research prototype."""
import numpy as np
from gate import warning
import live_adapter
from tcfm_mappo.joint_queue_execution import measured_future_walls
from vmas.simulator.utils import LINE_MIN_DIST


class CausalAdapter(live_adapter.LiveAdapter):
    def __init__(self, env, config, enabled=True):
        super().__init__(env, {})
        self.config, self.enabled = config, enabled
        self.attempts = np.zeros(env.scenario.world.batch_dim, dtype=int)
        self.trigger_trace = []
        self.gate_evaluations = 0

    def __call__(self, intended):
        if not self.enabled:
            return self.original(intended)
        sc = self.env.scenario
        step = sc.heterogeneous_channel.step_index
        for ep, (start, state, result) in list(self.active.items()):
            if step >= start+len(result["plan"]):
                del self.active[ep]
        selected = []
        config = self.config
        if step >= config["minimum_observations"] and step % config["period_steps"] == 0:
            positions = np.stack([a.state.pos.numpy() for a in self.env.agents], axis=1)
            velocities = np.stack([a.state.vel.numpy() for a in self.env.agents], axis=1)
            previous = sc.heterogeneous_channel.previous_delivered.numpy()
            masses = np.array([a.mass for a in self.env.agents])
            drags = np.array([a.drag if a.drag is not None else sc.world._drag for a in self.env.agents])
            for ep in range(len(intended)):
                if bool(sc.episode_completed[ep]) or ep in self.active or self.attempts[ep] >= config["maximum_attempts_per_episode"]:
                    continue
                walls = measured_future_walls(sc, ep, config["horizon"])
                decision = warning(positions[ep], velocities[ep], previous[ep], masses, drags,
                    walls, sc.agent_radius, LINE_MIN_DIST, float(sc.world.dt), sc.world._substeps,
                    horizon=config["horizon"], clearance=config["clearance"])
                self.gate_evaluations += 1
                if decision["trigger"]:
                    selected.append(ep)
                    self.attempts[ep] += 1
                    self.trigger_trace.append(dict(episode=ep, step=step, attempt=int(self.attempts[ep]),
                        decision=decision, positions=positions[ep].copy(), velocities=velocities[ep].copy(),
                        previous_force=previous[ep].copy(), masses=masses, drags=drags,
                        walls=walls, radius=sc.agent_radius, wall_padding=LINE_MIN_DIST,
                        dt=float(sc.world.dt), substeps=sc.world._substeps))
        # This schedule is constructed now from measurements, never loaded by case ID.
        self.schedule = {step: selected}
        return super().__call__(intended)
