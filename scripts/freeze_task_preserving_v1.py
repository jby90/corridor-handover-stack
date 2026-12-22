"""Create or verify the immutable CTSF task-preserving result manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/frozen_task_preserving_v1"
RESULT_ROOTS = (
    "results/task_preserving_formal_v1",
    "results/task_preserving_formal_summary_v1",
    "results/task_preserving_factorial_v1",
    "results/task_preserving_factorial_summary_v1",
    "results/task_preserving_figure_v1",
    "results/task_preserving_visual_v1",
)
FILES = (
    "results/task_preserving_formal_protocol_v1.json",
    "results/task_preserving_factorial_protocol_v1.json",
    "results/physical_learning_probe_v1/cc_mdfp_seed11/final_actor.pt",
    "results/physical_learning_probe_v1/cc_mdfp_seed23/final_actor.pt",
    "results/physical_learning_probe_v1/cc_mdfp_seed37_retry1/final_actor.pt",
    "src/tcfm_mappo/task_preserving_dynamic.py",
    "scripts/run_task_preserving_benchmark.py",
    "scripts/run_task_preserving_nominal_recovery.py",
    "scripts/summarize_task_preserving_benchmark.py",
    "scripts/summarize_task_preserving_factorial.py",
    "scripts/plot_task_preserving_benchmark.py",
    "scripts/render_task_preserving_trace.py",
    "tests/test_task_preserving_dynamic.py",
    "task_preserving_dynamic_report_zh.md",
    "ctsf_method_draft.md",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def inventory() -> list[dict]:
    paths = {ROOT / name for name in FILES}
    for directory in RESULT_ROOTS:
        paths.update(path for path in (ROOT / directory).rglob("*") if path.is_file())
    paths.discard(OUTPUT / "manifest.json")
    rows = []
    for path in sorted(paths):
        if not path.exists():
            raise FileNotFoundError(path)
        rows.append({
            "path": path.relative_to(ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": digest(path),
        })
    return rows


def payload(rows: list[dict]) -> dict:
    return {
        "kind": "immutable_ctsf_task_preserving_result_manifest",
        "version": 1,
        "created_date": "2026-09-09",
        "scope": {
            "formal_task_preserving_trajectories": 4800,
            "factorial_extension_trajectories": 960,
            "training_seeds": [11, 23, 37],
            "scene_seeds": [680000, 680001, 680002, 680003, 680004],
            "note": "Future experiments may read these files but must write to new directories.",
        },
        "files": rows,
    }


def canonical_hash(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def create() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=False)
    value = payload(inventory())
    value["payload_sha256"] = canonical_hash(value)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(value, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "files": len(value["files"]),
        "bytes": sum(row["size_bytes"] for row in value["files"]),
        "payload_sha256": value["payload_sha256"],
    }))


def verify() -> None:
    path = OUTPUT / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    expected = value.pop("payload_sha256")
    if canonical_hash(value) != expected:
        raise AssertionError("manifest payload hash mismatch")
    for row in value["files"]:
        source = ROOT / row["path"]
        if source.stat().st_size != row["size_bytes"] or digest(source) != row["sha256"]:
            raise AssertionError(f"frozen artifact changed: {row['path']}")
    print(json.dumps({"verified": True, "files": len(value["files"]), "payload_sha256": expected}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("create", "verify"))
    args = parser.parse_args()
    create() if args.mode == "create" else verify()


if __name__ == "__main__":
    main()
