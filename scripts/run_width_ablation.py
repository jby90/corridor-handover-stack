"""Frozen 2-reference x 2-width-source study, preserving the shared actor inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from benchmarl.algorithms import MappoConfig
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
from torchrl.envs.utils import ExplorationType, set_exploration_type

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_physical_learning_probe as probe
from scripts import run_stronger_controls as controls
from scripts.run_seed_replication import model_folder as previous_folder, spawn
from scripts.width_reference_control import learning_scenario, guide_scenario, make_width_task

METHODS = ("linear_bound", "cc_mdfp")
SEEDS = (11, 22, 33)
SCENES = {"id": 1619221, "ood_narrow": 1629221}
FILES = ("scripts/run_width_ablation.py", "scripts/width_reference_control.py",
         "scripts/linear_reference_control.py", "scripts/run_physical_learning_probe.py",
         "scripts/evaluate_online_terminal.py", "scripts/run_stronger_controls.py",
         "scripts/evaluate_physical_learning_safety.py", "scripts/diagnose_physical_terminal.py",
         "scripts/run_seed_replication.py", "results/sota_reference_v1/cc_mdfp_library.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_folder(study, method, seed, source):
    if source == "bound":
        return previous_folder(ROOT / "results/seed_replication_v1", method, seed)
    return study / "training" / f"{method}_seed{seed}"


def verify_frozen(study):
    frozen = read(study / "protocol.json")
    for name, expected in frozen["sources"].items():
        assert probe.digest(ROOT / name) == expected, name
    return frozen


def same_tensors(left, right):
    a = torch.load(left, map_location="cpu", weights_only=True)
    b = torch.load(right, map_location="cpu", weights_only=True)
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]) if torch.is_tensor(a[key]) else a[key] == b[key], key


def contracts(parent):
    # The older linear-control protocol predates top-level contract strings.
    original = read(ROOT / "results/physical_learning_probe_v1/nominal_seed11/protocol.json")
    return {key: parent.get(key, original[key]) for key in ("action_contract", "reward_contract")}


def prepare(study):
    study.mkdir(parents=True, exist_ok=False)
    old = ROOT / "results/seed_replication_v1"
    assert read(old / "training_audit.json")["passed"]
    assert read(old / "full_evaluation_audit.json")["passed"]
    inherited = read(old / "protocol.json")
    source_paths = [ROOT / name for name in FILES] + list((ROOT / "src/tcfm_mappo").glob("*.py"))
    sources = {p.relative_to(ROOT).as_posix(): probe.digest(p) for p in source_paths}
    frozen = dict(kind="reference_only_width_ablation", training_seeds=SEEDS, methods=METHODS,
        width_sources=("bound", "observed"), scene_seeds=SCENES, episodes=64, horizon=600,
        updates=64, frames_per_actor=524288, new_training_transitions=3145728,
        development_seeds={str(s): 989210 + s for s in SEEDS}, sources=sources,
        pd=inherited["pd"], previous_study_protocol_sha256=probe.digest(old / "protocol.json"),
        bound_actors={f"{m}_{s}": probe.digest(model_folder(study, m, s, "bound") / "final_actor.pt")
                      for s in SEEDS for m in METHODS},
        intervention="Only reference generator consumes observed width instead of its conservative lower bound. Keep both original capacity inputs to actor, common noise samples, reward, initial physical states, CBF and recovery. No z=0 shortcut. Historical bound actors are reused; six observed-reference actors are trained at the same budget and final checkpoint.",
        execution="GPU0 only, up to three workers; 128 envs, 8192 frames/update, 10 epochs, minibatch1024. Development only at updates0/32/64. No changes to old source or outputs.",
        evaluation="All 12 final actors on the same 128 fresh scenes, both CBF alone and with the same fast-PD recovery. Three inherited PD operating points; no new tuning or best-seed selection.",
        analysis="Per training seed and reference-by-width interaction. Describe seed mean/sample SD, not pooled independent scene significance. Training-seed replication is preliminary. Reused bound seed11 lacks an initial critic snapshot.",
        nonclaims="Fixed sigma=.02 and z=1.645 mean bound is a deterministic transform of observed width. This tests reference conservatism, not extra information, calibrated sensing, joint trajectory chance constraints, external SOTA or novelty. Safety layer still uses true geometry.")
    probe.write_json(study / "protocol.json", frozen)
    for name in sources:
        dst = study / "source_snapshot" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dst)
    print(json.dumps({k: frozen[k] for k in ("kind", "new_training_transitions", "scene_seeds")}))


def train_worker(study, method, seed):
    frozen = verify_frozen(study)
    torch.set_num_threads(1)
    folder = model_folder(study, method, seed, "observed")
    folder.mkdir(parents=True, exist_ok=False)
    old_folder = model_folder(study, method, seed, "bound")
    old = read(old_folder / "protocol.json")
    args = argparse.Namespace(seed=seed, method=method, device="cuda:0", updates=64,
        frames=8192, envs=128, epochs=10, minibatch=1024, eval_every=32, eval_envs=16, test_envs=64)
    task = make_width_task(**dict(old["task"], reference_width_source="observed"))
    cfg = ExperimentConfig(**old["experiment"])
    cfg.sampling_device = cfg.train_device = cfg.buffer_device = "cuda:0"
    cfg.save_folder = str(folder / "experiment")
    Path(cfg.save_folder).mkdir()
    assert cfg.max_n_iters == 64 and cfg.on_policy_collected_frames_per_batch == 8192
    assert cfg.on_policy_n_envs_per_worker == 128 and cfg.on_policy_n_minibatch_iters == 10
    assert cfg.on_policy_minibatch_size == 1024
    assert probe.source_snapshot() == old["source"]
    protocol = dict(kind="reference_only_width_training", arguments=vars(args), task=task.config,
        experiment=asdict(cfg), algorithm=asdict(MappoConfig.get_from_yaml()), model=asdict(MlpConfig.get_from_yaml()),
        source=old["source"], local_sources_sha256=frozen["sources"], training_transitions=524288,
        study_protocol_sha256=probe.digest(study / "protocol.json"),
        **contracts(old))
    probe.write_json(folder / "protocol.json", protocol)
    previous = probe.PhysicalLearningScenario
    probe.PhysicalLearningScenario = learning_scenario
    experiment = None
    try:
        experiment = Experiment(task=task, algorithm_config=MappoConfig.get_from_yaml(),
            model_config=MlpConfig.get_from_yaml(), critic_model_config=MlpConfig.get_from_yaml(),
            seed=seed, config=cfg, callbacks=[probe.TrainingAudit(folder, args, task.config)])
        torch.save(experiment.policy.state_dict(), folder / "initial_actor.pt")
        same_tensors(folder / "initial_actor.pt", old_folder / "initial_actor.pt")
        tensors = {f"{group}.{key}": value.detach().cpu().clone()
                   for group, loss in experiment.losses.items() for key, value in loss.state_dict().items()
                   if torch.is_tensor(value)}
        torch.save(tensors, folder / "initial_loss_tensors.pt")
        critic_check = (old_folder / "initial_loss_tensors.pt").exists()
        if critic_check:
            same_tensors(folder / "initial_loss_tensors.pt", old_folder / "initial_loss_tensors.pt")
        probe.evaluate(experiment.policy, task.config, "cuda:0", 989210 + seed,
                       16, folder, "development_0", "id")
        experiment.run()
        assert experiment.n_iters_performed == 64 and experiment.total_frames == 524288
        torch.save(experiment.policy.state_dict(), folder / "final_actor.pt")
        verify_frozen(study)
        assert probe.source_snapshot() == old["source"]
        probe.write_json(folder / "audit.json", dict(completed_updates=64, completed_training_frames=524288,
            initial_actor_equal_to_bound=True, initial_critic_equal_to_bound=critic_check,
            actor_sha256=probe.digest(folder / "final_actor.pt"),
            trace_sha256={p.name: probe.digest(p) for p in folder.glob("*.npz")}))
    finally:
        probe.PhysicalLearningScenario = previous
        if experiment is not None:
            experiment.close()


def workers(study, phase):
    verify_frozen(study)
    jobs = [(seed, method) for seed in SEEDS for method in METHODS] if phase == "train" else [(s, None) for s in SEEDS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = []
        for seed, method in jobs:
            command = [sys.executable, str(Path(__file__)), f"{phase}-worker", "--study", str(study), "--seed", str(seed)]
            if method:
                command += ["--method", method]
            futures.append(pool.submit(spawn, command, study / "logs" / f"{phase}_{method or 'all'}_{seed}.log"))
        for future in as_completed(futures):
            future.result()
    if phase == "train":
        actors = {f"{m}_{s}_{w}": probe.digest(model_folder(study, m, s, w) / "final_actor.pt")
                  for s in SEEDS for m in METHODS for w in ("bound", "observed")}
        probe.write_json(study / "training_complete.json", dict(completed_new_runs=6, actors=actors))


def load_actor(parent, actor, folder):
    cfg = ExperimentConfig(**parent["experiment"])
    cfg.sampling_device = cfg.train_device = cfg.buffer_device = "cpu"
    cfg.save_folder = str(folder)
    folder.mkdir()
    cfg.loggers, cfg.create_json = [], False
    exp = Experiment(task=make_width_task(**parent["task"]), algorithm_config=MappoConfig.get_from_yaml(),
        model_config=MlpConfig.get_from_yaml(), critic_model_config=MlpConfig.get_from_yaml(),
        seed=parent["arguments"]["seed"], config=cfg)
    exp.policy.load_state_dict(torch.load(actor, map_location="cpu", weights_only=True))
    exp.policy.eval()
    return exp


def evaluate(study, seed):
    frozen = verify_frozen(study)
    torch.set_num_threads(1)
    out = study / "evaluation" / (f"seed{seed}" if seed else "pd")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    original = controls.guide_scenario
    try:
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            if seed:
                complete = read(study / "training_complete.json")
                assert complete["completed_new_runs"] == 6
                for method in METHODS:
                    for width in ("bound", "observed"):
                        controls.guide_scenario = original if width == "bound" else guide_scenario
                        model = model_folder(study, method, seed, width)
                        parent = read(model / "protocol.json")
                        exp = load_actor(parent, model / "final_actor.pt", out / f"load_{method}_{width}")
                        try:
                            for mode in ("policy", "recovery"):
                                arm = out / f"{method}_{width}_{mode}"
                                rows.extend(controls.rollout(exp.policy, parent, method, mode,
                                    SCENES, 64, arm, frozen["pd"]["fast"]["gains"]))
                                probe.write_json(arm / "width_binding.json", dict(width_source=width,
                                    model_folder=str(model), actor_sha256=probe.digest(model / "final_actor.pt")))
                        finally:
                            exp.close()
                        assert probe.digest(model / "final_actor.pt") == complete["actors"][f"{method}_{seed}_{width}"]
            else:
                parent = read(model_folder(study, "cc_mdfp", 11, "bound") / "protocol.json")
                for name, gains in (("pd_old", (2., 1., 1.)), ("pd_fast", frozen["pd"]["fast"]["gains"]),
                                    ("pd_balanced", frozen["pd"]["balanced"]["gains"])):
                    rows.extend(controls.rollout(None, parent, "nominal", "pd", SCENES, 64, out / name, gains))
    finally:
        controls.guide_scenario = original
    verify_frozen(study)
    probe.write_json(out / "summary.json", dict(rows=rows,
        trace_sha256={p.relative_to(out).as_posix(): probe.digest(p) for p in out.glob("*/*.npz")}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "train", "train-worker", "evaluate", "evaluate-worker", "pd"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.phase == "prepare":
        prepare(study)
    elif args.phase in ("train", "evaluate"):
        workers(study, args.phase)
    elif args.phase == "train-worker":
        assert args.seed and args.method
        train_worker(study, args.method, args.seed)
    elif args.phase == "evaluate-worker":
        assert args.seed
        evaluate(study, args.seed)
    else:
        evaluate(study, None)


if __name__ == "__main__":
    main()
