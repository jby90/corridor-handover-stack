"""Post-training, matched safety intervention with validation-selected PD."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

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
sys.path.insert(0, str(ROOT / "src"))
from scripts.run_physical_learning_probe import contacts, digest, write_json
from tcfm_mappo.physical_learning import PhysicalLearningScenario
from tcfm_mappo.physical_learning_task import make_physical_learning_task

SAFETY = dict(safety_filter_mode="cbf", safety_lookahead=.7,
    safety_funnel_slope=.5, safety_contact_aware_funnel=True,
    safety_wall_margin=.03, safety_pair_margin=.02, safety_cbf_k0=16.,
    safety_cbf_k1=8., safety_projection_iterations=12)
GAINS = ((.95, .5, 1.), (1., .5, 1.), (2., 1., 1.),
         (2., 1., 2.), (4., 2., 2.), (4., 4., 2.))
SCENE_FIELDS = ("corridor_center", "corridor_direction", "corridor_width_batch",
    "observed_corridor_width", "conservative_corridor_width", "waypoint_positions", "task_commands")


class CommonGuideScenario(PhysicalLearningScenario):
    """The guide changes the input target, never the actual acceptance gate."""

    def __init__(self, method, guide_offset=.12):
        super().__init__(method)
        self.guide_offset = guide_offset

    def guide_target(self):
        batch = torch.arange(self.world.batch_dim, device=self.world.device)
        offset = self.guide_offset * (self.stage == 1).float()
        return self.waypoint_positions[batch, self.stage] + offset[:, None] * self.corridor_direction

    def observation(self, agent):
        obs = super().observation(agent)
        offset = self.guide_offset * (self.stage == 1).float()
        delta = offset[:, None] * self.corridor_direction
        if self.canonicalize_observation:
            delta = self._to_corridor_frame(delta)
        obs["ego"] = obs["ego"].clone()
        obs["ego"][:, 2:4] += delta
        return obs

    def pre_step(self):
        self.requested_world_force = torch.stack([a.state.force.clone() for a in self.world.agents], 1)
        super().pre_step()
        self.applied_world_force = torch.stack([a.action.u.clone() for a in self.world.agents], 1)


def pd_action(s, gains):
    pos = torch.stack([a.state.pos for a in s.world.agents], 1)
    vel = torch.stack([a.state.vel for a in s.world.agents], 1)
    center = pos.mean(1, keepdim=True)
    kp, ks, kd = gains
    force = (kp * (s.guide_target()[:, None] - center)
        + ks * (s.current_assigned_slots - (pos - center)) - kd * vel).clamp(-1, 1)
    canonical = s._to_corridor_frame(force).clamp(-1, 1)
    return torch.cat((canonical, torch.zeros((*canonical.shape[:-1], 4), device=pos.device)), -1)


def evaluate(policy, task_config, method, safe, gains, device, seed, episodes, folder, label, split, guide_offset=.12):
    torch.manual_seed(seed)
    np.random.seed(seed)
    config = dict(task_config)
    horizon = config.pop("max_steps")
    config.pop("reference_method")
    config.update(SAFETY)
    config.update(episode_mode="mission", geometry_split=split,
                  safety_filter_mode="cbf" if safe else "none")
    s = CommonGuideScenario(method, guide_offset=guide_offset)
    env = vmas.make_env(s, num_envs=episodes, device=device, seed=seed, **config)
    obs = env.reset()
    initial = {key: getattr(s, key).cpu().numpy().copy() for key in SCENE_FIELDS}
    initial["initial_contacts"] = contacts(s).cpu().numpy()
    positions = [torch.stack([a.state.pos.clone() for a in env.agents], 1)]
    samples = {key: [] for key in ("action", "applied_force", "requested_force", "stage", "stage_before",
        "reached", "complete", "contact", "distance", "exact_error", "safety_intervention", "safety_residual")}
    if policy is not None:
        policy.eval()
    started = time.perf_counter()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        for _ in range(horizon):
            if policy is None:
                action = pd_action(s, gains)
            else:
                observation = {key: torch.stack([o[key] for o in obs], 1) for key in obs[0]}
                td = TensorDict({"agents": TensorDict({"observation": TensorDict(observation,
                    batch_size=[episodes, s.n_agents])}, batch_size=[episodes, s.n_agents])}, batch_size=[episodes])
                action = policy(td)["agents", "action"]
            obs, _, _, _ = env.step(list(action.unbind(1)))
            positions.append(torch.stack([a.state.pos.clone() for a in env.agents], 1))
            values = dict(action=action, applied_force=s.applied_world_force, requested_force=s.requested_world_force,
                stage=s.stage, stage_before=s.stage_before, reached=s.just_reached_waypoint,
                complete=s.episode_completed, contact=s.collision_count, distance=s.center_distance,
                exact_error=s.exact_task_error, safety_intervention=s.safety_filter_intervention,
                safety_residual=s.safety_filter_max_residual)
            for key, value in values.items():
                samples[key].append(value.clone())
    arrays = {key: torch.stack(values, 1).cpu().numpy() for key, values in samples.items()}
    arrays.update(initial, positions=torch.stack(positions, 1).cpu().numpy())
    assert all(np.isfinite(a).all() for a in arrays.values())
    assert np.abs(arrays["applied_force"]).max() <= 1.000001
    done = arrays["complete"].any(1)
    first = np.where(done, arrays["complete"].argmax(1) + 1, horizon)
    active = np.arange(horizon)[None] < first[:, None]
    unsafe = ((arrays["contact"] > 0) & active).any(1) | (arrays["initial_contacts"] > 0)
    row = dict(label=label, method=method, controller="pd" if policy is None else "mappo",
        safe=safe, gains=gains, guide_offset=guide_offset, scene_seed=seed, split=split, episodes=episodes,
        complete=int(done.sum()), contact_free_complete=int((done & ~unsafe).sum()),
        contact_episodes=int(unsafe.sum()), mean_steps_capped=float(first.mean()),
        A_reached=int(((arrays["stage_before"] == 0) & arrays["reached"] & active).any(1).sum()),
        B_reached=int(((arrays["stage_before"] == 1) & arrays["reached"] & active).any(1).sum()),
        mean_intervention=float(arrays["safety_intervention"][active].mean()),
        max_residual=float(arrays["safety_residual"][active].max()),
        mean_integrated_force_squared=float((np.square(arrays["applied_force"]).sum((2, 3)) * active).sum(1).mean() * .1),
        elapsed_seconds=time.perf_counter() - started)
    np.savez_compressed(folder / f"{label}.npz", **arrays)
    write_json(folder / f"{label}.json", row)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--validation-envs", type=int, default=12)
    parser.add_argument("--test-envs", type=int, default=64)
    args = parser.parse_args()
    if min(args.validation_envs, args.test_envs) < 1:
        raise ValueError("Positive episode counts required")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    parents = {m: ROOT / "results/physical_learning_probe_v1" / f"{m}_seed11" for m in ("nominal", "cc_mdfp")}
    sources = {m: json.loads((p / "protocol.json").read_text(encoding="utf-8")) for m, p in parents.items()}
    for m, source in sources.items():
        for name, expected in source["local_sources_sha256"].items():
            assert digest(ROOT / name) == expected, name
        assert json.loads((parents[m] / "independent_geometry_audit.json").read_text())["passed"]
        assert json.loads((parents[m] / "policy_replay_audit.json").read_text())["passed"]
    protocol = dict(kind="post_training_common_safety_and_pd_diagnostic", arguments=vars(args),
        parent_protocols=sources, actor_sha256={m: digest(p / "final_actor.pt") for m, p in parents.items()},
        safety=SAFETY, gains=GAINS, guide_offset=.12,
        validation_seeds={"id": 1109221, "ood_narrow": 1119221},
        test_seeds={"id": 1129221, "ood_narrow": 1139221},
        selection="Nominal-reference PD only: maximize total contact-free completions across both validation splits, then minimize contacts, then capped steps, then candidate index. Six predeclared gain triples, not globally optimal.",
        safety_selection="Existing historical fixed CBF and B guide settings. No tuning of safety or actors on these tests.",
        information="Same true corridor frame and safety geometry; exact pose, velocity, shared assignment, clean LiDAR and common noisy width observations. Not a local-sensing experiment.",
        intervention="All arms get the same +.12 corridor-direction input-target offset at B; true waypoints and .16 distance/error gates are unchanged. Learned actors frozen; both offset and safety filter induce post-training distribution shift.",
        action="PD is converted to bounded canonical inputs and passed through the identical env.step path. All arms share canonical clipping, world clipping and optional world-force CBF. Actual pre-physics applied forces recorded separately from raw actions.",
        scope="Exploratory follow-up to unsafe single-seed learning. No retraining, new algorithm, external SOTA replication, continuous safety proof, or Q2-readiness claim.")
    protocol["script_sha256"] = digest(Path(__file__))
    write_json(folder / "protocol.json", protocol)
    shutil.copyfile(__file__, folder / Path(__file__).name)
    validation = []
    for index, gains in enumerate(GAINS):
        rows = [evaluate(None, sources["nominal"]["task"], "nominal", True, gains, args.device,
            seed, args.validation_envs, folder, f"validation_pd_{index}_{split}", split)
            for split, seed in protocol["validation_seeds"].items()]
        validation.append(dict(index=index, gains=gains,
            contact_free_complete=sum(r["contact_free_complete"] for r in rows),
            contact_episodes=sum(r["contact_episodes"] for r in rows),
            mean_steps_capped=float(np.mean([r["mean_steps_capped"] for r in rows]))))
    selected = min(validation, key=lambda r: (-r["contact_free_complete"], r["contact_episodes"], r["mean_steps_capped"], r["index"]))
    write_json(folder / "frozen_pd_selection.json", dict(selected=selected, candidates=validation))
    tests = []
    for split, seed in protocol["test_seeds"].items():
        tests.append(evaluate(None, sources["nominal"]["task"], "nominal", True, selected["gains"], args.device,
            seed, args.test_envs, folder, f"test_pd_{split}", split))
    for method, source in sources.items():
        config = ExperimentConfig(**source["experiment"])
        config.sampling_device = config.train_device = config.buffer_device = args.device
        config.save_folder = str(folder / f"load_{method}")
        Path(config.save_folder).mkdir()
        config.loggers, config.create_json = [], False
        experiment = Experiment(task=make_physical_learning_task(**source["task"]),
            algorithm_config=MappoConfig.get_from_yaml(), model_config=MlpConfig.get_from_yaml(),
            critic_model_config=MlpConfig.get_from_yaml(), seed=source["arguments"]["seed"], config=config)
        try:
            experiment.policy.load_state_dict(torch.load(parents[method] / "final_actor.pt", map_location=args.device, weights_only=True))
            for safe in (False, True):
                for split, seed in protocol["test_seeds"].items():
                    tests.append(evaluate(experiment.policy, source["task"], method, safe, None, args.device,
                        seed, args.test_envs, folder, f"test_{method}_{'cbf' if safe else 'none'}_{split}", split))
        finally:
            experiment.close()
    for method, parent in parents.items():
        assert digest(parent / "final_actor.pt") == protocol["actor_sha256"][method]
        for name, expected in sources[method]["local_sources_sha256"].items():
            assert digest(ROOT / name) == expected
    assert digest(Path(__file__)) == protocol["script_sha256"]
    write_json(folder / "summary.json", dict(pd_selection=selected, tests=tests, sources_unchanged=True,
        trace_sha256={p.name: digest(p) for p in folder.glob("*.npz")}))


if __name__ == "__main__":
    main()
