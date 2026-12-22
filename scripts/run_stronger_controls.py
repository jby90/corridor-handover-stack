"""Validation-only PD search and frozen fresh-scene reference comparison."""

import argparse
from dataclasses import asdict, replace
import itertools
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
from scripts import evaluate_online_terminal as online
from scripts.linear_reference_control import guide_scenario, make_linear_task
from scripts.run_physical_learning_probe import digest, write_json
from tcfm_mappo.physical_learning_task import make_physical_learning_task

VALIDATION = {"id": 1319221, "ood_narrow": 1329221}
TEST = {"id": 1419221, "ood_narrow": 1429221}
GAINS = list(itertools.product((1., 2., 4.), (.5, 1., 2.), (.5, 1., 2.)))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ranking(row):
    return (-row["contact_free_complete"], row["contact_episodes"], row["mean_steps_capped"], row["index"])


def rollout(policy, parent, method, mode, seeds, episodes, folder, gains):
    """Explicit process-local parameters of the unchanged audited rollout engine."""
    folder.mkdir(parents=True, exist_ok=False)
    previous = online.RECOVERY, online.SEEDS, online.CommonGuideScenario
    config = replace(online.RECOVERY, position_gain=gains[0], slot_gain=gains[1], damping=gains[2])
    online.RECOVERY, online.SEEDS, online.CommonGuideScenario = config, seeds, guide_scenario
    try:
        write_json(folder / "binding.json", dict(recovery=asdict(config), scene_seeds=seeds,
            method=method, mode=mode, guide_offset=0., episodes=episodes))
        return [online.evaluate(policy, parent, method, mode, split, episodes, folder) for split in seeds]
    finally:
        online.RECOVERY, online.SEEDS, online.CommonGuideScenario = previous


def load_actor(method, parent, actor, folder):
    config = ExperimentConfig(**parent["experiment"])
    config.sampling_device = config.train_device = config.buffer_device = "cpu"
    config.save_folder = str(folder)
    folder.mkdir()
    config.loggers, config.create_json = [], False
    make_task = make_linear_task if method == "linear_bound" else make_physical_learning_task
    exp = Experiment(task=make_task(**parent["task"]), algorithm_config=MappoConfig.get_from_yaml(),
        model_config=MlpConfig.get_from_yaml(), critic_model_config=MlpConfig.get_from_yaml(),
        seed=parent["arguments"]["seed"], config=config)
    exp.policy.load_state_dict(torch.load(actor, map_location="cpu", weights_only=True))
    exp.policy.eval()
    return exp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("tune", "test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--linear", type=Path, default=ROOT / "results/linear_reference_learning_v1")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    source = read(ROOT / "results/physical_learning_safety_v1/protocol.json")
    parent = source["parent_protocols"]["nominal"]
    files = [Path(__file__), ROOT / "scripts/evaluate_online_terminal.py",
        ROOT / "scripts/linear_reference_control.py", ROOT / "scripts/evaluate_physical_learning_safety.py"]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in files}
    for p in files:
        shutil.copyfile(p, out / p.name)
    protocol = dict(kind="stronger_pd_and_linear_reference_control", phase=args.phase,
        validation_seeds=VALIDATION, test_seeds=TEST, validation_episodes=24, test_episodes=64,
        gains=GAINS, script_sha256=hashes,
        pd_selection="Rank all 27 candidates on 24 ID + 24 narrow validation scenes by more contact-free completions, fewer contact episodes, lower capped mean steps, then fixed index. No test-set selection. All use original goals, no guide offset, same CBF.",
        test_design="Frozen ordinary PD and tuned PD; nominal/CC-MDFP/linear-bound actors both with CBF alone and with the SAME tuned nominal-PD progress-window recovery. 600 steps. Single paired training seed11.",
        limitations="Finite grid is stronger than prior tuning, not globally optimal or native external SOTA. Linear-bound isolates the reference geometry library; the conservative width input remains shared.",
        binding="Original online rollout reused unchanged; explicitly replace process-local recovery gains, scene seeds and scenario factory inside a restored context.")
    rows = []
    if args.phase == "tune":
        write_json(out / "protocol.json", protocol)
        candidates = []
        with torch.no_grad():
            for i, gains in enumerate(GAINS):
                batch = rollout(None, parent, "nominal", "pd", VALIDATION, 24, out / f"candidate_{i:02d}", gains)
                rows.extend(batch)
                candidates.append(dict(index=i, gains=gains,
                    contact_free_complete=sum(r["contact_free_complete"] for r in batch),
                    contact_episodes=sum(r["contact_episodes"] for r in batch),
                    mean_steps_capped=float(np.mean([r["mean_steps_capped"] for r in batch]))))
                write_json(out / "validation_progress.json", candidates)
        selected = min(candidates, key=ranking)
        write_json(out / "frozen_selection.json", dict(selected=selected, candidates=candidates,
            protocol_sha256=digest(out / "protocol.json"), source="validation only"))
    else:
        if args.selection is None:
            raise ValueError("Frozen validation selection is required")
        selection_path = args.selection.resolve()
        selection = read(selection_path)
        assert selection["selected"] == min(selection["candidates"], key=ranking)
        assert read(selection_path.parent / "protocol.json")["test_seeds"] == TEST
        assert selection["protocol_sha256"] == digest(selection_path.parent / "protocol.json")
        gains = selection["selected"]["gains"]
        parents = dict(source["parent_protocols"])
        parents["linear_bound"] = read(args.linear / "protocol.json")
        actors = {m: ROOT / f"results/physical_learning_probe_v1/{m}_seed11/final_actor.pt" for m in ("nominal", "cc_mdfp")}
        actors["linear_bound"] = args.linear / "final_actor.pt"
        for method in parents:
            for name, expected in parents[method]["local_sources_sha256"].items():
                assert digest(ROOT / name) == expected, name
        assert read(args.linear / "audit.json")["completed_training_frames"] == 524288
        protocol.update(frozen_selection=selection, selection_file=str(selection_path),
            selection_sha256=digest(selection_path), parents=parents,
            actors={m: dict(path=str(p), sha256=digest(p)) for m, p in actors.items()})
        write_json(out / "protocol.json", protocol)
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            for label, pd_gains in (("pd_original", (2., 1., 1.)), ("pd_tuned", gains)):
                rows.extend(rollout(None, parent, "nominal", "pd", TEST, 64, out / label, pd_gains))
            for method in ("nominal", "cc_mdfp", "linear_bound"):
                experiment = load_actor(method, parents[method], actors[method], out / f"load_{method}")
                try:
                    for mode in ("policy", "recovery"):
                        rows.extend(rollout(experiment.policy, parents[method], method, mode,
                            TEST, 64, out / f"{method}_{mode}", gains))
                finally:
                    experiment.close()
        assert all(digest(p) == protocol["actors"][m]["sha256"] for m, p in actors.items())
    assert all(digest(ROOT / name) == expected for name, expected in hashes.items())
    write_json(out / "summary.json", dict(rows=rows, sources_unchanged=True,
        trace_sha256={str(p.relative_to(out)): digest(p) for p in out.glob("*/*.npz")}))


if __name__ == "__main__":
    main()
