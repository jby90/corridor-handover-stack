"""Matched-budget learning diagnostic on the actual physical A/B/C task."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type
from benchmarl.algorithms import MappoConfig
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.experiment.callback import Callback
from benchmarl.models.mlp import MlpConfig
import vmas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.run_benchmarl_navigation_control import digest, source_snapshot, write_json
from tcfm_mappo.physical_learning import PhysicalLearningScenario
from tcfm_mappo.physical_learning_task import make_physical_learning_task


def contacts(s):
    result = torch.zeros(s.world.batch_dim, device=s.world.device)
    for i, agent in enumerate(s.world.agents):
        for other in s.world.agents[i + 1:]:
            result += s.world.is_overlapping(agent, other).float()
        for wall in s.walls:
            result += s.world.is_overlapping(agent, wall).float()
    return result


def evaluate(policy, config, device, seed, episodes, folder, label, split):
    numpy_state, python_state = np.random.get_state(), random.getstate()
    old_mode = policy.training
    try:
        with torch.random.fork_rng(devices=[torch.device(device).index or 0] if device.startswith("cuda") else []):
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            cfg = dict(config)
            horizon = cfg.pop("max_steps")
            method = cfg.pop("reference_method")
            cfg.update(episode_mode="mission", geometry_split=split)
            s = PhysicalLearningScenario(method)
            env = vmas.make_env(s, num_envs=episodes, device=device, seed=seed, **cfg)
            obs = env.reset()
            policy.eval()
            positions = [torch.stack([a.state.pos.clone() for a in env.agents], 1)]
            initial = {key: getattr(s, key).cpu().numpy().copy() for key in
                ("corridor_center", "corridor_direction", "corridor_width_batch", "observed_corridor_width",
                 "conservative_corridor_width", "waypoint_positions", "task_commands")}
            initial_contacts = contacts(s)
            samples = {key: [] for key in ("action", "reward", "stage", "stage_before", "reached", "complete",
                                          "contact", "distance", "exact_error")}
            with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                for _ in range(horizon):
                    observation = {key: torch.stack([o[key] for o in obs], 1) for key in obs[0]}
                    td = TensorDict({"agents": TensorDict({"observation": TensorDict(observation,
                        batch_size=[episodes, s.n_agents])}, batch_size=[episodes, s.n_agents])}, batch_size=[episodes])
                    action = policy(td)["agents", "action"]
                    obs, _, _, _ = env.step(list(action.unbind(1)))
                    positions.append(torch.stack([a.state.pos.clone() for a in env.agents], 1))
                    values = {"action": action, "reward": s.team_reward, "stage": s.stage,
                        "stage_before": s.stage_before, "reached": s.just_reached_waypoint,
                        "complete": s.episode_completed, "contact": s.collision_count,
                        "distance": s.center_distance, "exact_error": s.exact_task_error}
                    for key, value in values.items():
                        samples[key].append(value.clone())
            arrays = {key: torch.stack(values, 1).cpu().numpy() for key, values in samples.items()}
            arrays.update(initial, positions=torch.stack(positions, 1).cpu().numpy(),
                          initial_contacts=initial_contacts.cpu().numpy())
            assert all(np.isfinite(value).all() for value in arrays.values())
            done = arrays["complete"].any(1)
            first = np.where(done, arrays["complete"].argmax(1) + 1, horizon)
            active = np.arange(1, horizon + 1)[None] <= first[:, None]
            unsafe = ((arrays["contact"] > 0) & active).any(1) | (arrays["initial_contacts"] > 0)
            row = {"label": label, "scene_seed": seed, "episodes": episodes, "split": split,
                "complete": int(done.sum()), "contact_free_complete": int((done & ~unsafe).sum()),
                "contact_episodes": int(unsafe.sum()), "mean_steps_capped": float(first.mean()),
                "mean_return_to_first_completion_or_timeout": float((arrays["reward"] * active).sum(1).mean()),
                "A_reached": int(((arrays["stage_before"] == 0) & arrays["reached"] & active).any(1).sum()),
                "B_reached": int(((arrays["stage_before"] == 1) & arrays["reached"] & active).any(1).sum())}
            np.savez_compressed(folder / f"{label}.npz", **arrays)
            write_json(folder / f"{label}.json", row)
            print(json.dumps(row), flush=True)
            return row
    finally:
        policy.train(old_mode)
        np.random.set_state(numpy_state)
        random.setstate(python_state)


class TrainingAudit(Callback):
    def __init__(self, folder, args, task_config):
        super().__init__()
        self.folder, self.args, self.task_config = folder, args, task_config
        self.rows = []
        self.started = time.perf_counter()

    def on_train_end(self, training_td, group):
        update = self.experiment.n_iters_performed + 1
        row = {"updates": update, "frames": self.experiment.total_frames,
               "wall_seconds": time.perf_counter() - self.started}
        for key, value in training_td.items(include_nested=True, leaves_only=True):
            if torch.is_tensor(value) and value.is_floating_point():
                assert torch.isfinite(value).all(), key
                row[str(key)] = float(value.mean())
        self.rows.append(row)
        write_json(self.folder / "training.json", self.rows)
        if update % self.args.eval_every == 0 or update == self.args.updates:
            evaluate(self.experiment.policy, self.task_config, self.args.device, 989210 + self.args.seed,
                self.args.eval_envs, self.folder, f"development_{update}", "id")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("nominal", "cc_mdfp"), required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--frames", type=int, default=8192)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=32)
    parser.add_argument("--eval-envs", type=int, default=16)
    parser.add_argument("--test-envs", type=int, default=64)
    args = parser.parse_args()
    if min(args.updates, args.frames, args.envs, args.epochs, args.minibatch,
           args.eval_every, args.eval_envs, args.test_envs) < 1 or args.frames % args.envs:
        raise ValueError("Invalid batch or budget")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    task = make_physical_learning_task(reference_method=args.method, geometry_split="train", task_sequence_split="train",
        capacity_noise_std=.02, capacity_confidence_z=1.645, safety_filter_mode="none")
    config = ExperimentConfig.get_from_yaml()
    config.sampling_device = config.train_device = config.buffer_device = args.device
    config.evaluation = config.render = False
    config.loggers = ["csv"]
    config.create_json = True
    config.max_n_frames, config.max_n_iters = None, args.updates
    config.on_policy_collected_frames_per_batch = args.frames
    config.on_policy_n_envs_per_worker = args.envs
    config.on_policy_n_minibatch_iters = args.epochs
    config.on_policy_minibatch_size = args.minibatch
    config.checkpoint_at_end = True
    config.save_folder = str(folder / "experiment")
    Path(config.save_folder).mkdir()
    source = source_snapshot()
    local_sources = {str(p.relative_to(ROOT)): digest(p) for p in (ROOT / "src/tcfm_mappo").glob("*.py")}
    local_sources["scripts/run_physical_learning_probe.py"] = digest(Path(__file__))
    local_sources["results/sota_reference_v1/cc_mdfp_library.json"] = digest(ROOT / "results/sota_reference_v1/cc_mdfp_library.json")
    protocol = {"kind": "paired_physical_task_learning_diagnostic", "arguments": vars(args),
        "source": source, "local_sources_sha256": local_sources, "task": task.config,
        "experiment": asdict(config), "algorithm": asdict(MappoConfig.get_from_yaml()), "model": asdict(MlpConfig.get_from_yaml()),
        "training_transitions": args.updates * args.frames,
        "scope": "New action-driven physical A/B/C adapter with common physical reward, shared actual task gate and no PD/tracking/CBF. Not native external SOTA, novelty, or a converged-baseline claim.",
        "information": "Exact common centroid/pose and true corridor frame; clean 24-ray LiDAR; both actors directly receive the same observed and conservative widths (Gaussian observation std .02). Not strictly local sensing or full uncertainty-safe control.",
        "action_contract": "Historical VMAS action specification retained: two physical controls plus four unused communication channels. Neither reference method reads the communication actions. World-frame force is clamped to [-1,1] after canonical rotation, before native dynamics.",
        "reward_contract": "15*centroid_progress + 2*task_potential_decrease - .15*task_potential - contact_count - .01*physical_action_change - .25*actual_width_violation + 10*waypoint + 20*completion - .01. Potential=(1-geometry_column_weight)*exact commanded formation error; reset on stage switch. Shared ordinary shaping, not a policy-invariance theorem.",
        "evaluation": "Full 600-step missions; no reset in stored evaluation traces. Summaries truncate at first physical completion. Includes initial and final-step sampled VMAS contacts, not continuous/substep safety.",
        "selection": "Final weights only; development seed 989210+seed; independent ID/narrow seeds 999210+seed and 1009210+seed. No checkpoint selection or tuning on these test results."}
    write_json(folder / "protocol.json", protocol)
    for name, expected in local_sources.items():
        snapshot = folder / "source_snapshot" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, snapshot)
        assert digest(snapshot) == expected
    callback = TrainingAudit(folder, args, task.config)
    experiment = Experiment(task=task, algorithm_config=MappoConfig.get_from_yaml(), model_config=MlpConfig.get_from_yaml(),
        critic_model_config=MlpConfig.get_from_yaml(), seed=args.seed, config=config, callbacks=[callback])
    torch.save(experiment.policy.state_dict(), folder / "initial_actor.pt")
    evaluate(experiment.policy, task.config, args.device, 989210 + args.seed, args.eval_envs, folder, "development_0", "id")
    experiment.run()
    torch.save(experiment.policy.state_dict(), folder / "final_actor.pt")
    for split, offset in (("id", 999210), ("ood_narrow", 1009210)):
        evaluate(experiment.policy, task.config, args.device, offset + args.seed, args.test_envs,
                 folder, f"independent_{split}", split)
    assert source_snapshot() == source
    assert all(digest(ROOT / name) == value for name, value in local_sources.items())
    write_json(folder / "audit.json", {"completed_updates": experiment.n_iters_performed,
        "completed_training_frames": experiment.total_frames, "sources_unchanged": True,
        "trace_sha256": {p.name: digest(p) for p in folder.glob("*.npz")},
        "scope": protocol["scope"]})


if __name__ == "__main__":
    main()
