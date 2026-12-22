"""Post-timeout counterfactuals from bit-exact frozen-policy replays."""

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type
from benchmarl.algorithms import MappoConfig
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
import vmas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_physical_learning_safety import CommonGuideScenario, SAFETY, SCENE_FIELDS, pd_action
from scripts.run_physical_learning_probe import contacts, digest, write_json
from scripts.run_benchmarl_navigation_control import source_snapshot
from tcfm_mappo.physical_learning_task import make_physical_learning_task

BRANCHES = ("policy_cbf", "policy_no_cbf", "nominal_pd_cbf")


def policy_action(policy, obs, s):
    count = s.world.batch_dim
    observation = {key: torch.stack([o[key] for o in obs], 1) for key in obs[0]}
    td = TensorDict({"agents": TensorDict({"observation": TensorDict(observation,
        batch_size=[count, s.n_agents])}, batch_size=[count, s.n_agents])}, batch_size=[count])
    return policy(td)["agents", "action"]


def fork_env(env):
    fork = copy.deepcopy(env)
    for original, cloned in zip(env.agents, fork.agents):
        assert original is not cloned
        for field in ("pos", "vel"):
            a, b = getattr(original.state, field), getattr(cloned.state, field)
            assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    assert fork.scenario.world is fork.world
    return fork


def replay(policy, source, method, path):
    with np.load(path, allow_pickle=False) as loaded:
        original = {k: loaded[k] for k in loaded.files}
    row = json.loads(path.with_suffix(".json").read_text())
    seed = row["scene_seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = dict(source["task"])
    cfg.pop("max_steps")
    cfg.pop("reference_method")
    cfg.update(SAFETY, episode_mode="mission", geometry_split=row["split"])
    s = CommonGuideScenario(method, guide_offset=0.)
    env = vmas.make_env(s, num_envs=row["episodes"], device="cpu", seed=seed, **cfg)
    obs = env.reset()
    for key in SCENE_FIELDS:
        np.testing.assert_array_equal(getattr(s, key).numpy(), original[key])
    np.testing.assert_array_equal(torch.stack([a.state.pos for a in env.agents], 1).numpy(), original["positions"][:, 0])
    for t in range(600):
        action = policy_action(policy, obs, s)
        obs, _, _, _ = env.step(list(action.unbind(1)))
        values = dict(action=action, requested_force=s.requested_world_force, applied_force=s.applied_world_force,
            stage=s.stage, stage_before=s.stage_before, contact=s.collision_count,
            distance=s.center_distance, exact_error=s.exact_task_error, complete=s.episode_completed)
        for key, value in values.items():
            np.testing.assert_array_equal(value.numpy(), original[key][:, t])
        np.testing.assert_array_equal(torch.stack([a.state.pos for a in env.agents], 1).numpy(), original["positions"][:, t + 1])
    return env, original


def extend(policy, env, branch, original, method, split, folder, horizon):
    s = env.scenario
    if branch == "policy_no_cbf":
        s.safety_filter_mode = "none"
    elif branch == "nominal_pd_cbf":
        s.reference_method = "nominal"
        s._refresh_reference(torch.arange(env.num_envs))
    obs = [s.observation(a) for a in env.agents]
    failed = ~original["complete"].any(1)
    initial = {key: getattr(s, key).numpy().copy() for key in SCENE_FIELDS}
    initial.update(eligible_timeout=failed, initial_contacts=contacts(s).numpy().copy(), initial_stage=s.stage.numpy().copy())
    positions = [torch.stack([a.state.pos.clone() for a in env.agents], 1)]
    velocities = [torch.stack([a.state.vel.clone() for a in env.agents], 1)]
    samples = {key: [] for key in ("action", "applied_force", "requested_force", "stage", "stage_before",
        "reached", "complete", "contact", "distance", "exact_error", "safety_intervention", "safety_residual")}
    for _ in range(horizon):
        action = pd_action(s, (2., 1., 1.)) if branch == "nominal_pd_cbf" else policy_action(policy, obs, s)
        obs, _, _, _ = env.step(list(action.unbind(1)))
        positions.append(torch.stack([a.state.pos.clone() for a in env.agents], 1))
        velocities.append(torch.stack([a.state.vel.clone() for a in env.agents], 1))
        values = dict(action=action, applied_force=s.applied_world_force, requested_force=s.requested_world_force,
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
    active = np.arange(horizon)[None] < first[:, None]
    unsafe = ((data["contact"] > 0) & active).any(1) | (data["initial_contacts"] > 0)
    label = f"{method}_{split}_{branch}"
    row = dict(label=label, method=method, split=split, branch=branch, extension_steps=horizon,
        eligible_timeouts=int(failed.sum()), recovered=int((failed & done).sum()),
        contact_free_recovered=int((failed & done & ~unsafe).sum()), contact_episodes=int((failed & unsafe).sum()),
        mean_extension_steps_capped=float(first[failed].mean()),
        final_median_distance=float(np.median(data["distance"][failed, -1])),
        final_median_error=float(np.median(data["exact_error"][failed, -1])))
    np.savez_compressed(folder / f"{label}.npz", **data)
    write_json(folder / f"{label}.json", row)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extension", type=int, default=200)
    args = parser.parse_args()
    if args.extension < 1:
        raise ValueError("Positive extension horizon required")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    parent = ROOT / "results/physical_learning_guide_v1"
    previous = json.loads((parent / "protocol.json").read_text(encoding="utf-8"))["parent_protocol"]
    previous_summary = json.loads((parent / "summary.json").read_text())
    assert json.loads((parent / "independent_audit.json").read_text())["passed"]
    source_files = [Path(__file__), ROOT / "scripts/evaluate_physical_learning_safety.py"]
    frozen = {str(p.relative_to(ROOT)): digest(p) for p in source_files}
    protocol = dict(parent=str(parent), previous_protocol=previous, extension_steps=args.extension,
        branches=BRANCHES, script_sha256=frozen,
        parent_trace_sha256={n: h for n, h in previous_summary["trace_sha256"].items() if "_cbf_" in n},
        selection="All original timeouts from both fixed actors, both reused test splits; no success selection.",
        interventions="After 600 exact replayed steps, independently deepcopy the complete environment three times. Continue unchanged policy+CBF, remove only CBF, or replace policy/reference by nominal-reference PD(2,1,1)+same CBF. No target shift or acceptance change.",
        scope="Post-hoc diagnostic extension from selected timeout states, not deployment, new independent test scenes, restored original success rates, training or independent novelty.")
    write_json(folder / "protocol.json", protocol)
    for p in source_files:
        shutil.copyfile(p, folder / p.name)
    torch.set_num_threads(1)
    rows, replays = [], []
    for method, source in previous["parent_protocols"].items():
        assert source_snapshot() == source["source"]
        for name, expected in source["local_sources_sha256"].items():
            assert digest(ROOT / name) == expected
        config = ExperimentConfig(**source["experiment"])
        config.sampling_device = config.train_device = config.buffer_device = "cpu"
        config.save_folder = str(folder / f"load_{method}")
        Path(config.save_folder).mkdir()
        config.loggers, config.create_json = [], False
        experiment = Experiment(task=make_physical_learning_task(**source["task"]),
            algorithm_config=MappoConfig.get_from_yaml(), model_config=MlpConfig.get_from_yaml(),
            critic_model_config=MlpConfig.get_from_yaml(), seed=source["arguments"]["seed"], config=config)
        actor = ROOT / "results/physical_learning_probe_v1" / f"{method}_seed11/final_actor.pt"
        assert digest(actor) == previous["actor_sha256"][method]
        try:
            experiment.policy.load_state_dict(torch.load(actor, map_location="cpu", weights_only=True))
            experiment.policy.eval()
            with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                for split in previous["test_seeds"]:
                    name = f"test_{method}_cbf_{split}.npz"
                    assert digest(parent / name) == protocol["parent_trace_sha256"][name]
                    env, original = replay(experiment.policy, source, method, parent / name)
                    replays.append(dict(file=name, bit_exact=True, transitions=600 * env.num_envs))
                    write_json(folder / "replays.json", replays)
                    for branch in BRANCHES:
                        rows.append(extend(experiment.policy, fork_env(env), branch, original, method, split, folder, args.extension))
                        np.testing.assert_array_equal(torch.stack([a.state.pos for a in env.agents], 1).numpy(), original["positions"][:, -1])
        finally:
            experiment.close()
        assert digest(actor) == previous["actor_sha256"][method]
        assert source_snapshot() == source["source"]
    assert all(digest(ROOT / name) == expected for name, expected in frozen.items())
    write_json(folder / "summary.json", dict(rows=rows, replays=replays, sources_unchanged=True,
        trace_sha256={p.name: digest(p) for p in folder.glob("*.npz")}))


if __name__ == "__main__":
    main()
