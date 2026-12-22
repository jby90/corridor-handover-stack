"""Verify a physical-state VMAS clone retains faults and replays identically."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import run_c3mr_coupled_delay_cbf_baseline as runner  # noqa: E402
from scripts import run_task_preserving_cmr_pilot as pilot  # noqa: E402
from scripts.run_c3mr_stress_calibration import PROFILES  # noqa: E402
from scripts.run_physical_learning_probe import write_json  # noqa: E402
from tcfm_mappo.delay_lead_ablation import DelayLeadAblationForkEnvFactory  # noqa: E402
from tcfm_mappo.heterogeneous_execution import FAULT_CONDITIONS  # noqa: E402
from tcfm_mappo.predictive_actuator_barrier import CoupledActuatorBarrierScenario  # noqa: E402


PROTOCOL = ROOT / "results/c3mr_coupled_delay_cbf_protocol_v1/protocol.json"
ACTOR = "actor_seed33"
FROZEN = ROOT / "results/c3mr_coupled_delay_cbf_v1" / ACTOR / "coupled_delay_cbf"
OUTPUT = ROOT / "results/counterfactual_clone_smoke_v1"
SNAPSHOT_STEP = 65
FOLLOW_STEPS = 20


def state(env) -> dict[str, torch.Tensor]:
    scenario = env.scenario
    channel = scenario.heterogeneous_channel
    return {
        "positions": torch.stack([agent.state.pos.clone() for agent in env.agents], dim=1),
        "velocities": torch.stack([agent.state.vel.clone() for agent in env.agents], dim=1),
        "stage": scenario.stage.clone(),
        "contact": scenario.collision_count.clone(),
        "center": scenario.corridor_center.clone(),
        "direction": scenario.corridor_direction.clone(),
        "width": scenario.corridor_width_batch.clone(),
        "channel_step": torch.tensor(channel.step_index),
        "previous_delivered": channel.previous_delivered.clone(),
        "command_history": (
            torch.stack(channel.command_history)
            if channel.command_history else channel.previous_delivered.new_empty((0, *channel.previous_delivered.shape))
        ),
        "remaining_noise": channel.force_noise[channel.step_index:channel.step_index + FOLLOW_STEPS].clone(),
        "remaining_holds": channel.hold_table[channel.step_index:channel.step_index + FOLLOW_STEPS].clone(),
    }


def compare(left, right, label: str) -> float:
    a = state(left)
    b = state(right)
    maximum = 0.0
    for key in a:
        if not torch.equal(a[key], b[key]):
            difference = (a[key].float() - b[key].float()).abs().max().item()
            raise RuntimeError(f"Clone diverged at {label}/{key}: max difference={difference}")
        if a[key].numel():
            maximum = max(maximum, float((a[key].float() - b[key].float()).abs().max().item()))
    return maximum


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    runner.verify_protocol(protocol)
    evaluation = protocol["evaluation"]
    actor_spec = next(actor for actor in protocol["actors"] if actor["label"] == ACTOR)
    actor_protocol = json.loads((ROOT / actor_spec["run"] / "protocol.json").read_text(encoding="utf-8"))
    with np.load(next(FROZEN.glob("task_preserving*.npz")), allow_pickle=False) as recorded:
        actions = torch.from_numpy(recorded["action"].copy())
        recorded_positions = torch.from_numpy(recorded["positions"].copy())
    torch.manual_seed(int(evaluation["scene_seed"]))
    np.random.seed(int(evaluation["scene_seed"]))
    torch.set_num_threads(1)
    scenario = CoupledActuatorBarrierScenario(
        "continuous", "affine",
        fault_condition=FAULT_CONDITIONS[evaluation["condition"]],
        fault_seed=int(evaluation["fault_seed"]),
        fault_horizon=int(evaluation["horizon"]),
        lead_scale=float(evaluation["lead_scale"]),
        delay_tube_scale=float(evaluation["delay_tube_scale"]),
        delay_tube_max_extra=float(evaluation["delay_tube_max_extra"]),
        delay_tube_disturbance_bound=float(evaluation["delay_tube_disturbance_bound"]),
        pair_tube_max_extra=float(evaluation["pair_tube_max_extra"]),
    )
    config = dict(actor_protocol["task"])
    config.pop("max_steps", None)
    config.pop("reference_method", None)
    config.update(pilot.SAFETY)
    config.update(
        PROFILES[evaluation["stress_profile"]],
        episode_mode="mission", geometry_split="train",
        task_sequence_split="passage", safety_filter_mode="cbf",
        tracking_gain=0.0,
    )
    factory = DelayLeadAblationForkEnvFactory(pilot.vmas.make_env, "full")
    env = factory(
        scenario, num_envs=int(evaluation["episodes_per_actor"]), device="cpu",
        seed=int(evaluation["scene_seed"]), continuous_actions=True,
        max_steps=int(evaluation["horizon"]), **config,
    )
    env.reset()
    base = env._base_env
    if not torch.equal(state(base)["positions"], recorded_positions[:, 0]):
        raise RuntimeError("Initial scene does not match frozen trajectory")
    with torch.no_grad():
        for step in range(SNAPSHOT_STEP):
            env.step(list(actions[:, step].unbind(1)))
            if not torch.equal(state(base)["positions"], recorded_positions[:, step + 1]):
                raise RuntimeError(f"Frozen action replay diverged at step {step}")
        clone = copy.deepcopy(base)
        compare(base, clone, "snapshot")
        for step in range(SNAPSHOT_STEP, SNAPSHOT_STEP + FOLLOW_STEPS):
            current_action = list(actions[:, step].unbind(1))
            base.step(current_action)
            clone.step(current_action)
            compare(base, clone, f"step_{step}")
            if not torch.equal(state(base)["positions"], recorded_positions[:, step + 1]):
                raise RuntimeError(f"Original replay diverged at step {step}")
    report = {
        "actor": ACTOR,
        "episodes": int(evaluation["episodes_per_actor"]),
        "snapshot_step": SNAPSHOT_STEP,
        "follow_steps": FOLLOW_STEPS,
        "frozen_action_replay_exact": True,
        "clone_future_fault_tables_equal": True,
        "clone_state_and_future_steps_exact": True,
        "scope": "Environment state and recorded-action replay only; policy, liveness monitor and CMR bookkeeping were not cloned.",
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
