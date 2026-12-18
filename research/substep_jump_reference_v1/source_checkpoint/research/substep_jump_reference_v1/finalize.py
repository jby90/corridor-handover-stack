"""Freeze the completed fixed cohort and actual collected test evidence."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    destination, snapshot = HERE / "stage_audit.json", HERE / "source_checkpoint"
    if destination.exists() or snapshot.exists():
        raise FileExistsError("Preserve completed stage")
    result = read(HERE / "evaluation.json")
    assert result["complete"] and result["new_full_rollouts"] == 432
    previous = read(HERE.parent / "motion_observation_contract_v1/stage_audit.json")
    primary = read(ROOT / "results/c3mr_contact_mitigation_final_protocol_v1/protocol.json")
    legacy = read(ROOT / "research/intervention_opportunity_v1/budget12/source_lock.json")
    for mapping in (previous["hashes"], primary["source_sha256"], legacy, read(HERE / "runs/source_lock.json")):
        for key, value in mapping.items():
            assert digest(ROOT / key) == value, key
    for actor in primary["actors"]:
        assert digest(ROOT / actor["run"] / "final_actor.pt") == actor["actor_sha256"]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")))
    xml = HERE / "pytest_results.xml"
    command = [sys.executable, "-m", "pytest", "research/substep_jump_reference_v1/test_projection.py",
        "research/substep_jump_reference_v1/test_contract.py", "tests/test_joint_queue_projection.py",
        "research/native_substep_contact_v1/test_physics.py", "-q", "--junitxml", str(xml)]
    test = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert test.returncode == 0, test.stdout + test.stderr
    suites = list(ET.parse(xml).getroot().iter("testsuite"))
    count = sum(int(s.attrib["tests"]) for s in suites)
    assert count == 21 and all(int(s.attrib.get(k, 0)) == 0 for s in suites for k in ("failures", "errors", "skipped"))
    shutil.copy2(ROOT / "research/intervention_opportunity_v1/continuation_status.json", HERE / "prior_continuation_status.json")
    snapshot.mkdir()
    for source in HERE.glob("*.py"):
        target = snapshot / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    files = [p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".json", ".npz", ".xml")]
    audit = dict(complete=True, utc=datetime.now(timezone.utc).isoformat(),
        legacy_sources_unchanged=len(legacy), primary_sources_unchanged=len(primary["source_sha256"]),
        prior_checkpoint_files_unchanged=len(previous["hashes"]), actors_unchanged=len(primary["actors"]),
        new_full_rollouts=432, unique_reused_scene_clusters=48, actor_conditions=3,
        tests_new=9, tests_total=count, actual_test_output=test.stdout + test.stderr,
        endpoint_and_substep_metrics_both_retained=True, no_extra_force_telemetry=True,
        safe_backup_implemented=False, theoretical_originality_established=False,
        objective_achieved=False, goal_status="active", required_exec_sessions_running=False,
        aggregates=result["aggregates"], hashes={str(p.relative_to(ROOT)): digest(p) for p in files})
    destination.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k not in ("hashes", "actual_test_output")}))


if __name__ == "__main__":
    main()
