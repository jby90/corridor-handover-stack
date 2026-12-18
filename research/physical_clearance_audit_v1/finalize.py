"""Freeze read-only geometry audit without changing any efficacy definition."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from research.probabilistic_hold_reference_v1.run import read, write, digest


def main():
    if (HERE / "stage_audit.json").exists():
        raise FileExistsError(HERE / "stage_audit.json")
    parent = read(HERE.parent / "continuous_temperature_reference_v1/stage_audit.json")
    for key, value in parent["hashes"].items():
        assert digest(ROOT / key) == value, key
    results = read(HERE / "runs/results.json")
    assert results["complete"] and len(results["records"]) == 6
    assert sum(r["native_contact_frames"] for r in results["records"]) == 7
    assert sum(r["literal_overlap_frames"] for r in results["records"]) == 2
    assert not sum(r["native_count_disagreements"] for r in results["records"])
    for key, value in read(HERE / "runs/source_lock.json").items():
        assert digest(ROOT / key) == value, key
    suites = list(ET.parse(HERE / "pytest_results.xml").getroot().iter("testsuite"))
    assert sum(int(s.attrib["tests"]) for s in suites) == 2
    assert not any(int(s.attrib.get(k, 0)) for s in suites for k in ("failures", "errors", "skipped"))
    files = [p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and p.suffix in (".py", ".md", ".npz", ".json", ".xml")]
    write(HERE / "stage_audit.json", dict(complete=True, tests_total=2, frozen_parent_verified=True,
        native_counts_independently_exact=True, native_contact_frames=7, literal_overlap_frames=2,
        new_efficacy_rollouts=0, theory_originality_established=False, objective_achieved=False,
        hashes={str(p.relative_to(ROOT)): digest(p) for p in files}))
    print(dict(complete=True, tests_total=2, native_frames=7, literal_overlap_frames=2), flush=True)


if __name__ == "__main__":
    main()
