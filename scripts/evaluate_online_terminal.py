"""Shared ordinary progress-window recovery on fresh full-mission scenes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type
from benchmarl.algorithms import MappoConfig
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
import vmas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_physical_terminal import policy_action
from scripts.evaluate_physical_learning_safety import CommonGuideScenario, SAFETY, SCENE_FIELDS
from scripts.run_physical_learning_probe import contacts, digest, write_json
from scripts.run_benchmarl_navigation_control import source_snapshot
from tcfm_mappo.physical_learning_task import make_physical_learning_task
from tcfm_mappo.recovery import RecoveryConfig, RecoveryControl

RECOVERY = RecoveryConfig(mode="stagnation50", window=50, minimum_progress=.02,
    position_gain=2., slot_gain=1., damping=1.)
SEEDS = {"id": 1219221, "ood_narrow": 1229221}


def nominal_pd_action(s):
    """Compute ordinary task slots without changing the actor's reference state."""
    positions = torch.stack([a.state.pos for a in s.world.agents], 1)
    velocities = torch.stack([a.state.vel for a in s.world.agents], 1)
    center = positions.mean(1)
    command = s._current_task_command()
    scale = torch.ones(s.world.batch_dim, device=s.world.device)
    local = s._weighted_local_slots(command, scale)
    indices = s._slot_indices(positions, center, command, scale, s.corridor_direction, local)
    rotated = s._rotate_local_slots(local, s.corridor_direction)
    slots = torch.gather(rotated, 1, indices[..., None].expand(-1, -1, 2))
    target = s.waypoint_positions[torch.arange(s.world.batch_dim, device=s.world.device), s.stage]
    force = (RECOVERY.position_gain * (target[:, None] - center[:, None])
        + RECOVERY.slot_gain * (slots - (positions - center[:, None]))
        - RECOVERY.damping * velocities).clamp(-1, 1)
    canonical = s._to_corridor_frame(force).clamp(-1, 1)
    return torch.cat((canonical, torch.zeros((*canonical.shape[:-1], 4), device=s.world.device)), -1)


def evaluate(policy, source, method, mode, split, episodes, folder):
    seed = SEEDS[split]
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = dict(source["task"])
    horizon = cfg.pop("max_steps")
    cfg.pop("reference_method")
    cfg.update(SAFETY, episode_mode="mission", geometry_split=split)
    s = CommonGuideScenario(method, guide_offset=0.)
    env = vmas.make_env(s, num_envs=episodes, device="cpu", seed=seed, **cfg)
    obs = env.reset()
    control = RecoveryControl(RECOVERY, episodes, "cpu")
    initial = {key: getattr(s, key).numpy().copy() for key in SCENE_FIELDS}
    initial["initial_contacts"] = contacts(s).numpy().copy()
    positions = [torch.stack([a.state.pos.clone() for a in env.agents], 1)]
    velocities = [torch.stack([a.state.vel.clone() for a in env.agents], 1)]
    samples = {key: [] for key in ("action", "actor_action", "pd_action", "recovery_active", "newly_active",
        "target_distance_before", "applied_force", "requested_force", "stage", "stage_before", "reached",
        "complete", "contact", "distance", "exact_error", "safety_intervention", "safety_residual")}
    for _ in range(horizon):
        center = torch.stack([a.state.pos for a in env.agents], 1).mean(1)
        target = s.waypoint_positions[torch.arange(episodes), s.stage]
        distance = torch.linalg.vector_norm(target - center, dim=-1)
        if mode == "recovery":
            active, newly_active = control.decide(s.step_count, s.stage, distance)
        else:
            active = torch.full((episodes,), mode == "pd", dtype=torch.bool)
            newly_active = active & (s.step_count == 0)
        pd = nominal_pd_action(s)
        actor = policy_action(policy, obs, s) if mode != "pd" else torch.zeros_like(pd)
        action = torch.where(active[:, None, None], pd, actor)
        obs, _, _, _ = env.step(list(action.unbind(1)))
        positions.append(torch.stack([a.state.pos.clone() for a in env.agents], 1))
        velocities.append(torch.stack([a.state.vel.clone() for a in env.agents], 1))
        values = dict(action=action, actor_action=actor, pd_action=pd, recovery_active=active,
            newly_active=newly_active, target_distance_before=distance,
            applied_force=s.applied_world_force, requested_force=s.requested_world_force,
            stage=s.stage, stage_before=s.stage_before, reached=s.just_reached_waypoint,
            complete=s.episode_completed, contact=s.collision_count, distance=s.center_distance,
            exact_error=s.exact_task_error, safety_intervention=s.safety_filter_intervention,
            safety_residual=s.safety_filter_max_residual)
        for key, value in values.items():
            samples[key].append(value.clone())
    data = {key: torch.stack(values, 1).numpy() for key, values in samples.items()}
    data.update(initial, positions=torch.stack(positions, 1).numpy(), velocities=torch.stack(velocities, 1).numpy())
    assert all(np.isfinite(a).all() for a in data.values())
    done = data["complete"].any(1)
    first = np.where(done, data["complete"].argmax(1) + 1, horizon)
    valid = np.arange(horizon)[None] < first[:, None]
    unsafe = ((data["contact"] > 0) & valid).any(1) | (data["initial_contacts"] > 0)
    pd_steps = (data["recovery_active"] & valid).sum(1)
    triggered = (data["newly_active"] & valid).any(1)
    first_trigger = np.where(triggered, data["newly_active"].argmax(1), -1)
    label = f"test_{method}_{mode}_{split}"
    row = dict(label=label, method=method, mode=mode, safe=True, guide_offset=0., scene_seed=seed,
        split=split, episodes=episodes, complete=int(done.sum()), contact_free_complete=int((done & ~unsafe).sum()),
        contact_episodes=int(unsafe.sum()), mean_steps_capped=float(first.mean()),
        A_reached=int(((data["stage_before"] == 0) & data["reached"] & valid).any(1).sum()),
        B_reached=int(((data["stage_before"] == 1) & data["reached"] & valid).any(1).sum()),
        mean_integrated_force_squared=float((np.square(data["applied_force"]).sum((2, 3)) * valid).sum(1).mean() * .1),
        triggered_episodes=int(triggered.sum()), mean_pd_steps=float(pd_steps.mean()),
        pd_step_fraction=float(pd_steps.sum() / valid.sum()),
        mean_first_trigger_step=float(first_trigger[triggered].mean()) if triggered.any() else None,
        no_pd_contact_free_complete=int((done & ~unsafe & (pd_steps == 0)).sum()),
        pd_assisted_contact_free_complete=int((done & ~unsafe & (pd_steps > 0)).sum()))
    np.savez_compressed(folder / f"{label}.npz", **data)
    write_json(folder / f"{label}.json", row)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError("Positive episode count required")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    source = json.loads((ROOT / "results/physical_learning_safety_v1/protocol.json").read_text(encoding="utf-8"))
    files = (Path(__file__), ROOT / "scripts/diagnose_physical_terminal.py",
             ROOT / "scripts/evaluate_physical_learning_safety.py")
    frozen = {str(p.relative_to(ROOT)): digest(p) for p in files}
    protocol = dict(kind="shared_ordinary_online_terminal_feedback", previous_protocol=source,
        scene_seeds=SEEDS, episodes=args.episodes, horizon=600, recovery=asdict(RECOVERY),
        script_sha256=frozen, safety=SAFETY,
        selection="No tuning on these scenes. Inherit the existing stagnation50 controller (50 steps, .02 m net progress) and PD gains (2,1,1) from prior validation. Trigger applies to every stage and latches to mission end. Original target inputs, no offsets.",
        comparison="Both frozen actors, with and without identical ordinary nominal-reference PD recovery; pure nominal PD. Same full 600-step missions, CBF, actuator codec and actual physical acceptance.",
        information="Exact shared poses, velocities, current waypoint/stage and task command; no access to future failure labels. Same historical true-geometry CBF. Not purely local sensing.",
        scope="Fresh scene seeds, but one existing training seed. Standard recovery baseline, not new training, novel algorithm, optimal tuning, continuous safety proof or SOTA replication.")
    write_json(folder / "protocol.json", protocol)
    for p in files:
        shutil.copyfile(p, folder / p.name)
    torch.set_num_threads(1)
    rows = []
    for method, parent in source["parent_protocols"].items():
        assert source_snapshot() == parent["source"]
        for name, expected in parent["local_sources_sha256"].items():
            assert digest(ROOT / name) == expected
        config = ExperimentConfig(**parent["experiment"])
        config.sampling_device = config.train_device = config.buffer_device = "cpu"
        config.save_folder = str(folder / f"load_{method}")
        Path(config.save_folder).mkdir()
        config.loggers, config.create_json = [], False
        experiment = Experiment(task=make_physical_learning_task(**parent["task"]),
            algorithm_config=MappoConfig.get_from_yaml(), model_config=MlpConfig.get_from_yaml(),
            critic_model_config=MlpConfig.get_from_yaml(), seed=parent["arguments"]["seed"], config=config)
        actor = ROOT / "results/physical_learning_probe_v1" / f"{method}_seed11/final_actor.pt"
        assert digest(actor) == source["actor_sha256"][method]
        try:
            experiment.policy.load_state_dict(torch.load(actor, map_location="cpu", weights_only=True))
            experiment.policy.eval()
            with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                for mode in (("policy", "recovery", "pd") if method == "nominal" else ("policy", "recovery")):
                    for split in SEEDS:
                        rows.append(evaluate(experiment.policy, parent, method, mode, split, args.episodes, folder))
        finally:
            experiment.close()
        assert digest(actor) == source["actor_sha256"][method]
        assert source_snapshot() == parent["source"]
    assert all(digest(ROOT / name) == expected for name, expected in frozen.items())
    write_json(folder / "summary.json", dict(rows=rows, sources_unchanged=True,
        trace_sha256={p.name: digest(p) for p in folder.glob("*.npz")}))


if __name__ == "__main__":
    main()
