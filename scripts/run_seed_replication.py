"""Frozen multi-seed study orchestration; bounded local workers and auditable logs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_stronger_controls import load_actor, rollout
from scripts.run_physical_learning_probe import digest, write_json

METHODS = ("nominal", "linear_bound", "cc_mdfp")
SEEDS = (11, 22, 33)
SCENES = {"id": 1519221, "ood_narrow": 1529221}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_pd(validation):
    frozen = read(validation / "frozen_selection.json")
    audit = read(validation / "independent_audit.json")
    assert audit["passed"]
    assert frozen["protocol_sha256"] == digest(validation / "protocol.json")
    candidates = []
    for c in frozen["candidates"]:
        rows = [r for r in audit["traces"] if r["file"].startswith(f"candidate_{c['index']:02d}/")]
        assert len(rows) == 2
        candidates.append(dict(c, mean_force_squared=float(np.mean([r["mean_force_squared"] for r in rows]))))
    reliable = [c for c in candidates if c["contact_free_complete"] == 48 and c["contact_episodes"] == 0]
    fastest = min(reliable, key=lambda c: (c["mean_steps_capped"], c["index"]))
    near = [c for c in reliable if c["mean_steps_capped"] <= 1.01 * fastest["mean_steps_capped"]]
    balanced = min(near, key=lambda c: (c["mean_force_squared"], c["mean_steps_capped"], c["index"]))
    assert fastest["index"] == frozen["selected"]["index"]
    return dict(fast=fastest, balanced=balanced,
        selection="On the existing validation set only: reliable candidates within 1% of the minimum capped mean time, then lowest force-squared integral. Not the full PD Pareto frontier.", candidates=candidates)


def model_folder(study, method, seed):
    if seed != 11:
        return study / "training" / f"{method}_seed{seed}"
    if method == "linear_bound":
        return ROOT / "results/linear_reference_learning_v1"
    return ROOT / "results/physical_learning_probe_v1" / f"{method}_seed11"


def prepare(study):
    study.mkdir(parents=True, exist_ok=False)
    validation = ROOT / "results/stronger_pd_validation_v1"
    worker = ROOT / "scripts/train_seed_replication.py"
    protocol = dict(kind="three_seed_reference_replication", training_seeds=SEEDS,
        new_training_seeds=(22, 33), methods=METHODS, scene_seeds=SCENES, episodes=64, horizon=600,
        training_updates=64, transitions_per_actor=524288, new_training_transitions=6 * 524288,
        development_seeds={str(s): 989210 + s for s in (22, 33)},
        worker_sha256=digest(worker), runner_sha256=digest(Path(__file__)),
        pd=select_pd(validation), validation_selection_sha256=digest(validation / "frozen_selection.json"),
        training="Six new independent processes, matched method triplets for seeds22/33; original seed11 final actors reused. GPU0 only, up to three workers. No core-source edits or reward changes.",
        evaluation="All nine final actors on identical fresh ID/narrow scenes, with CBF alone and with the SAME frozen fast-PD recovery. Old, fast and near-fast low-cost PD are separate deterministic controls; not repeated as independent training seeds.",
        analysis="Report every training seed, descriptive mean and sample SD across seeds, and task-sequence/B-stage activation strata. Do not treat repeated scenes or PD copies as independent samples, select best seeds, or learn a router from failure labels.",
        limitations="Three seeds are preliminary. The linear baseline keeps the same conservative width bound. No new uncertainty mechanism, SOTA replication or Q2-readiness claim.")
    write_json(study / "protocol.json", protocol)
    print(json.dumps(protocol, default=str), flush=True)


def spawn(command, logfile):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with logfile.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
            stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    if completed.returncode:
        raise RuntimeError(f"Worker failed ({completed.returncode}); log: {logfile}")
    print(f"FINISHED {logfile.stem}", flush=True)


def train(study):
    protocol = read(study / "protocol.json")
    assert digest(ROOT / "scripts/train_seed_replication.py") == protocol["worker_sha256"]
    jobs = [(seed, method) for seed in (22, 33) for method in METHODS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(spawn, [sys.executable, str(ROOT / "scripts/train_seed_replication.py"),
            "--study", str(study), "--seed", str(seed), "--method", method],
            study / "logs" / f"train_{method}_{seed}.log") for seed, method in jobs]
        for future in as_completed(futures):
            future.result()
    checked = []
    for seed in (22, 33):
        for filename in ("initial_actor.pt", "initial_loss_tensors.pt"):
            reference = torch.load(model_folder(study, "nominal", seed) / filename, map_location="cpu", weights_only=True)
            for method in ("linear_bound", "cc_mdfp"):
                actual = torch.load(model_folder(study, method, seed) / filename, map_location="cpu", weights_only=True)
                assert reference.keys() == actual.keys()
                for key in reference:
                    if torch.is_tensor(reference[key]):
                        assert torch.equal(reference[key], actual[key]), (seed, method, key)
                    else:
                        assert reference[key] == actual[key]
            checked.append(dict(seed=seed, file=filename, identical=True))
    write_json(study / "training_complete.json", dict(completed_runs=6, paired_initialization=checked,
        actors={f"{m}_{s}": digest(model_folder(study, m, s) / "final_actor.pt") for s in SEEDS for m in METHODS}))


def evaluate(study, seed):
    torch.set_num_threads(1)
    protocol = read(study / "protocol.json")
    out = study / "evaluation" / (f"seed{seed}" if seed else "pd")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        if seed:
            assert read(study / "training_complete.json")["completed_runs"] == 6
            for method in METHODS:
                folder = model_folder(study, method, seed)
                parent = read(folder / "protocol.json")
                actor = folder / "final_actor.pt"
                expected = digest(actor)
                exp = load_actor(method, parent, actor, out / f"load_{method}")
                try:
                    for mode in ("policy", "recovery"):
                        rows.extend(rollout(exp.policy, parent, method, mode, SCENES, 64,
                            out / f"{method}_{mode}", protocol["pd"]["fast"]["gains"]))
                finally:
                    exp.close()
                assert digest(actor) == expected
        else:
            parent = read(model_folder(study, "nominal", 11) / "protocol.json")
            for label, gains in (("pd_old", (2., 1., 1.)), ("pd_fast", protocol["pd"]["fast"]["gains"]),
                                 ("pd_balanced", protocol["pd"]["balanced"]["gains"])):
                rows.extend(rollout(None, parent, "nominal", "pd", SCENES, 64, out / label, gains))
    write_json(out / "summary.json", dict(rows=rows,
        trace_sha256={p.relative_to(out).as_posix(): digest(p) for p in out.glob("*/*.npz")}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "train", "pd", "evaluate", "evaluate-seed"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.phase != "prepare":
        protocol = read(study / "protocol.json")
        assert digest(Path(__file__)) == protocol["runner_sha256"]
        assert protocol["scene_seeds"] == SCENES
    if args.phase == "prepare":
        prepare(study)
    elif args.phase == "train":
        train(study)
    elif args.phase == "pd":
        evaluate(study, None)
    elif args.phase == "evaluate-seed":
        if args.seed is None:
            raise ValueError("A seed is required")
        evaluate(study, args.seed)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(spawn, [sys.executable, str(Path(__file__)), "evaluate-seed",
                "--study", str(study), "--seed", str(seed)], study / "logs" / f"evaluate_{seed}.log") for seed in SEEDS]
            for future in as_completed(futures):
                future.result()


if __name__ == "__main__":
    main()
