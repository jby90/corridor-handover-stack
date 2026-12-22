from pathlib import Path
from research.stopped_event_checkpoint_v1.seal import ROOT, read, write, digest, verify_inventory
from research.shared_public_model_reference_v1.common import JOBS, actor_record, assert_lock as parent_lock

HERE = Path(__file__).resolve().parent
PARENT = ROOT / 'research/shared_public_model_reference_v1'


def hashes():
    paths = list(HERE.glob('*.py'))+[HERE / 'PROTOCOL.md']
    paths += [ROOT / name for name in read(PARENT / 'input_lock.json')['files']]
    for name in ('research/rotating_capture_reference_v1', 'research/capture_tracking_reference_v1'):
        folder = ROOT / name
        paths += [p for p in folder.glob('*.py')]+[folder / 'inventory.json']
    paths += [ROOT / 'research/causal_capture_planning_reference_v1/planner.py',
              ROOT / 'research/strong_reference_seed_transfer_v1/analysis/profile.py']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def assert_lock():
    parent_lock()
    lock = read(HERE / 'input_lock.json')
    assert lock['jobs'] == JOBS and lock['files'] == hashes()
    actor_record('actor_seed22')
    return lock
