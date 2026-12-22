"""Re-evaluate the fixed native field using endpoints and recorded public walls.

No World.step, actor, delivered-action or latent fault input is used by the field
evaluator. Actual substep forces are read only by the posthoc comparison layer.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "third_party/VMAS"))
from vmas.simulator.core import Agent, Box, Landmark, Line, Sphere, World


class NativeField:
    def __init__(self):
        self.world = World(48, torch.device("cpu"), dim_c=4, x_semidim=3., y_semidim=3., substeps=3)
        for i in range(5):
            self.world.add_agent(Agent(name=f"agent_{i}", collide=True, shape=Sphere(.07),
                                       max_speed=.8, silent=False))
        for i in range(2):
            self.world.add_landmark(Landmark(name=f"corridor_wall_{i}", collide=True,
                                             movable=False, rotatable=False, shape=Box(length=1.2, width=3.)))
        for i in range(2):
            self.world.add_landmark(Landmark(name=f"boundary_{i}", collide=True,
                                             movable=False, shape=Line(length=6.)))
        self.world.reset(None)

    def walls(self, center, direction, width):
        center, direction, width = [torch.as_tensor(x, dtype=torch.float32) for x in (center, direction, width)]
        normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
        angle = torch.atan2(direction[:, 1], direction[:, 0]).unsqueeze(-1)
        for i, sign in enumerate((1., -1.)):
            wall = self.world.landmarks[i]
            wall.set_pos(center+sign*(width/2+1.5)[:, None]*normal, batch_index=None)
            wall.set_rot(angle, batch_index=None)
        for i, y in enumerate((3., -3.)):
            self.world.landmarks[i+2].set_pos(torch.tensor([[0., y]]).repeat(48, 1), batch_index=None)
            self.world.landmarks[i+2].set_rot(torch.zeros(48, 1), batch_index=None)

    def __call__(self, positions):
        positions = torch.as_tensor(positions, dtype=torch.float32)
        assert positions.shape == (48, 5, 2)
        for i, agent in enumerate(self.world.agents):
            agent.set_pos(positions[:, i], batch_index=None)
        self.world.entity_index_map = {entity: i for i, entity in enumerate(self.world.entities)}
        self.world.forces_dict = {entity: torch.zeros(48, 2) for entity in self.world.entities}
        self.world.torques_dict = {entity: torch.zeros(48, 1) for entity in self.world.entities}
        self.world._apply_vectorized_enviornment_force()
        return torch.stack([self.world.forces_dict[agent] for agent in self.world.agents], 1).numpy().copy()


def main():
    torch.set_num_threads(1)
    old = ROOT / "research/motion_observation_contract_v1"
    with np.load(old / "replay/motion_telemetry.npz") as saved:
        p0, p3 = saved["before_position"], saved["after_position"]
        v3 = saved["after_velocity"]
        # Labels remain outside NativeField and its input interface.
        environmental = saved["total_force"].astype(float)-saved["action_force"].astype(float)
    path = next((old / "replay/actor_seed22").glob("task_preserving*.npz"))
    with np.load(path) as saved:
        center, direction, width = [saved[key] for key in ("corridor_center_trace", "corridor_direction_trace", "corridor_width")]
        done = saved["complete"]
    steps = np.where(done.any(1), done.argmax(1)+1, 600)
    active = np.broadcast_to((np.arange(600)[None] < steps[:, None])[:, :, None], (48, 600, 5))
    field = NativeField()
    c0, c2 = np.empty_like(p0), np.empty_like(p0)
    start = time.perf_counter()
    for t in range(600):
        field.walls(center[:, t], direction[:, t], width[:, t])
        c0[:, t] = field(p0[:, t])
        # Endpoint inverse in double, then the actual float32 field interface.
        c2[:, t] = field(p3[:, t].astype(float)-v3[:, t].astype(float)/30)
        if (t+1) % 100 == 0:
            print(json.dumps(dict(completed_frames=t+1, batch=48)), flush=True)
    runtime = time.perf_counter()-start
    errors = [np.max(np.abs(c0-environmental[:, :, 0]), -1), np.max(np.abs(c2-environmental[:, :, 2]), -1)]
    result = dict(batch_semantics_preserved=48, frames=600, field_evaluations=1200,
                  runtime_seconds=runtime, runtime_is_offline_field_loop_not_controller_latency=True,
                  world_step_calls=0, new_native_jobs=0, original_theory=False,
                  field_inputs=["completed endpoint positions and final velocity", "recorded current wall geometry", "fixed model"],
                  force_truth_used_only_as_posthoc_label=True,
                  results={name: dict(max_all=float(error.max()), max_active=float(error[active].max()),
                                     active_robot_frames_over_1e_minus5=int((active & (error > 1e-5)).sum()))
                           for name, error in zip(("C0", "C2_from_endpoint"), errors)},
                  certified_inverse_force_observations=0, native_efficacy=False)
    np.savez_compressed(HERE / "endpoint_field_values.npz", C0=c0, C2=c2)
    (HERE / "endpoint_field_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
