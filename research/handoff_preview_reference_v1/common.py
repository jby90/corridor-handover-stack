from pathlib import Path
from research.stopped_event_checkpoint_v1.seal import ROOT, read, write, digest
from research.capture_full_mission_reference_v1.common import JOBS, actor_record, assert_lock as parent_lock

HERE = Path(__file__).resolve().parent
PARENT = ROOT / 'research/capture_full_mission_reference_v1'


def hashes():
    paths = list(HERE.glob('*.py'))+[HERE / 'PROTOCOL.md']
    paths += [ROOT / name for name in read(PARENT / 'input_lock.json')['files']]
    paths += [PARENT / 'inventory.json']+list(PARENT.glob('*.py'))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def assert_lock():
    parent_lock()
    lock = read(HERE / 'input_lock.json')
    assert lock['jobs'] == JOBS and lock['files'] == hashes()
    actor_record('actor_seed22')
    return lock
