"""Native MAPPO/navigation positive control, not a formation or DGPPO result."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type
import vmas
from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.experiment.callback import Callback
from benchmarl.models.mlp import MlpConfig

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def source_snapshot():
    result = {}
    for name in ("BenchMARL", "VMAS"):
        root = ROOT / "third_party" / name
        result[name] = {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "status": subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True),
            "files": {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*"))
                      if p.suffix in (".py", ".yaml") and ".git" not in p.parts},
        }
    return result


def summarize_trace(positions, goals, radius, contact_tolerance):
    """State-sampled contact through first simultaneous arrival, including t=0."""
    distance = np.linalg.norm(positions - goals[:, None], axis=-1)
    reached = (distance < radius).all(-1)
    horizon = positions.shape[1] - 1
    success = reached.any(-1)
    first = np.where(success, reached.argmax(-1), horizon)
    pair_distance = np.linalg.norm(positions[:, :, :, None] - positions[:, :, None, :], axis=-1)
    pairs = np.triu(np.ones(pair_distance.shape[-2:], dtype=bool), k=1)
    contact = ((pair_distance <= 2 * radius + contact_tolerance) & pairs).any(axis=(-2, -1))
    active = np.arange(horizon + 1)[None] <= first[:, None]
    any_contact = (contact & active).any(-1)
    return {
        "episodes": len(positions), "arrived": int(success.sum()),
        "contact_free_arrived": int((success & ~any_contact).sum()),
        "contact_episodes_to_arrival_or_timeout": int(any_contact.sum()),
        "mean_initial_goal_distance": float(distance[:, 0].mean()),
        "mean_final_goal_distance": float(distance[:, -1].mean()),
        "mean_steps_capped": float(first.mean()),
        "final_all_on_goal": int(reached[:, -1].sum()),
    }


def evaluate(policy, task_config, device, seed, episodes, output, label):
    numpy_state, python_state = np.random.get_state(), random.getstate()
    was_training = policy.training
    env = None
    try:
        # Evaluation must not consume the collector or optimizer's random stream.
        with torch.random.fork_rng(devices=[torch.device(device).index or 0] if device.startswith("cuda") else []):
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            cfg = dict(task_config)
            horizon = cfg.pop("max_steps")
            env = vmas.make_env("navigation", num_envs=episodes, device=device, seed=seed, **cfg)
            obs = env.reset()
            policy.eval()
            positions = [torch.stack([a.state.pos.clone() for a in env.agents], 1)]
            goals = torch.stack([a.goal.state.pos.clone() for a in env.agents], 1)
            actions, rewards = [], []
            with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                for _ in range(horizon):
                    td = TensorDict({"agents": TensorDict({"observation": torch.stack(obs, 1)},
                                                         batch_size=[episodes, cfg["n_agents"]])}, batch_size=[episodes])
                    action = policy(td)["agents", "action"].clamp(-1, 1)
                    obs, rew, _, _ = env.step(list(action.unbind(1)))
                    actions.append(action.clone())
                    rewards.append(torch.stack(rew, 1))
                    positions.append(torch.stack([a.state.pos.clone() for a in env.agents], 1))
            arrays = {"positions": torch.stack(positions, 1).cpu().numpy(),
                      "goals": goals.cpu().numpy(), "actions": torch.stack(actions, 1).cpu().numpy(),
                      "rewards": torch.stack(rewards, 1).cpu().numpy()}
            assert all(np.isfinite(x).all() for x in arrays.values())
            summary = summarize_trace(arrays["positions"], arrays["goals"],
                                      cfg["agent_radius"], env.scenario.min_collision_distance)
            summary.update(label=label, seed=seed)
            np.savez_compressed(output / f"{label}.npz", **arrays)
            write_json(output / f"{label}.json", summary)
            print(json.dumps(summary), flush=True)
            return summary
    finally:
        policy.train(was_training)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        # Raw headless VMAS Environment has no close method; no viewer was opened.


class Diagnostic(Callback):
    def __init__(self, output, task_config, args):
        super().__init__()
        self.output, self.task_config, self.args = output, task_config, args
        self.started = time.perf_counter()
        self.rows = []

    def on_train_end(self, training_td, group):
        step = self.experiment.n_iters_performed + 1
        row = {"updates": step, "frames": self.experiment.total_frames,
               "wall_seconds": time.perf_counter() - self.started}
        for key, value in training_td.items(include_nested=True, leaves_only=True):
            if torch.is_tensor(value) and value.is_floating_point():
                if not torch.isfinite(value).all():
                    raise FloatingPointError(str(key))
                row[str(key)] = float(value.mean())
        self.rows.append(row)
        write_json(self.output / "training.json", self.rows)
        if step % self.args.eval_every == 0 or step == self.args.updates:
            evaluate(self.experiment.policy, self.task_config, self.args.device,
                     969210 + self.args.seed, self.args.eval_envs, self.output, f"development_{step}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--frames", type=int, default=8192)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=32)
    parser.add_argument("--eval-envs", type=int, default=32)
    parser.add_argument("--test-envs", type=int, default=128)
    args = parser.parse_args()
    if min(args.updates, args.frames, args.envs, args.epochs, args.minibatch,
           args.eval_every, args.eval_envs, args.test_envs) < 1 or args.frames % args.envs:
        raise ValueError("Positive sizes and divisible collection frames required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    task = VmasTask.NAVIGATION.get_from_yaml()
    cfg = ExperimentConfig.get_from_yaml()
    cfg.sampling_device = cfg.train_device = cfg.buffer_device = args.device
    cfg.render = cfg.evaluation = False
    cfg.loggers = ["csv"]
    cfg.create_json = True
    cfg.max_n_frames, cfg.max_n_iters = None, args.updates
    cfg.on_policy_collected_frames_per_batch = args.frames
    cfg.on_policy_n_envs_per_worker = args.envs
    cfg.on_policy_n_minibatch_iters = args.epochs
    cfg.on_policy_minibatch_size = args.minibatch
    cfg.checkpoint_at_end = True
    cfg.save_folder = str(output / "experiment")
    Path(cfg.save_folder).mkdir()
    algorithm = MappoConfig.get_from_yaml()
    model = MlpConfig.get_from_yaml()
    snapshot = source_snapshot()
    protocol = {"kind": "native_benchmarl_navigation_learning_control", "arguments": vars(args),
        "runner_sha256": digest(Path(__file__)), "source": snapshot,
        "packages": {name: version(name) for name in ("torch", "torchrl", "tensordict", "benchmarl", "vmas", "numpy")},
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else "cpu",
        "task": task.config, "experiment": asdict(cfg), "algorithm": asdict(algorithm), "model": asdict(model),
        "training_transitions": args.updates * args.frames,
        "optimizer_minibatches_per_group": args.updates * args.epochs * ((args.frames + args.minibatch - 1) // args.minibatch),
        "scope": "Unmodified local BenchMARL MAPPO and VMAS navigation; declared orchestration overrides. Not DGPPO, formation-task evidence, or novelty.",
        "evaluation": "Deterministic fixed 100-step traces, no reset after arrival. First simultaneous assigned-goal arrival uses agent radius; state-sampled pair contact <=2r+0.005 through arrival/timeout incl t=0. Final distances also reported. No continuous-time safety guarantee.",
        "selection": "Fixed final checkpoint only; development seeds 969210+seed; final-only independent test seed 979210+seed. No early stopping or selection by test.",
        "positive_control_gate": "Descriptive only: >=80% arrival and >=70% contact-free arrival on final independent scenes; no statistical claim or paper-reproduction target."}
    write_json(output / "protocol.json", protocol)
    diagnostic = Diagnostic(output, task.config, args)
    experiment = Experiment(task=task, algorithm_config=algorithm, model_config=model,
                            critic_model_config=MlpConfig.get_from_yaml(), seed=args.seed,
                            config=cfg, callbacks=[diagnostic])
    evaluate(experiment.policy, task.config, args.device, 969210 + args.seed,
             args.eval_envs, output, "development_0")
    torch.save(experiment.policy.state_dict(), output / "initial_actor.pt")
    experiment.run()
    torch.save(experiment.policy.state_dict(), output / "final_actor.pt")
    final = evaluate(experiment.policy, task.config, args.device, 979210 + args.seed,
                     args.test_envs, output, "independent_final")
    assert source_snapshot() == snapshot
    assert digest(Path(__file__)) == protocol["runner_sha256"]
    write_json(output / "audit.json", {"completed_updates": experiment.n_iters_performed,
        "completed_frames": experiment.total_frames, "sources_unchanged": True,
        "positive_control_gate_passed": final["arrived"] / args.test_envs >= .8 and final["contact_free_arrived"] / args.test_envs >= .7,
        "final_actor_sha256": digest(output / "final_actor.pt"),
        "files_sha256": {p.name: digest(p) for p in output.glob("*.npz")},
        "limitation": protocol["scope"]})


if __name__ == "__main__":
    main()
