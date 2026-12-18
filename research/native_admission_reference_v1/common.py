from pathlib import Path

from research.stopped_event_checkpoint_v1.seal import ROOT, read, write, digest, verify_inventory
from research.handoff_preview_reference_v1.common import actor_record, assert_lock as parent_lock

HERE = Path(__file__).resolve().parent
PARENT = ROOT / 'research/handoff_preview_reference_v1'
ATTRIBUTION = ROOT / 'research/startup_mode_attribution_v1'
JOBS = {name: dict(id=name, actor='actor_seed22', scene_seed=31415926,
    fault_seed=27182818, episodes=6, horizon=600, DASR_enabled=False,
    physical_gpu=gpu, prediction_horizon=12)
    for name, gpu in (('unchanged', 0), ('admitted', 1))}


def hashes():
    paths = list(HERE.glob('*.py')) + [HERE / 'PROTOCOL.md']
    paths += [ROOT / p for p in read(PARENT / 'input_lock.json')['files']]
    paths += [PARENT / 'inventory.json', ATTRIBUTION / 'inventory.json',
        ATTRIBUTION / 'analysis/admission.py', ATTRIBUTION / 'attribution.py',
        ATTRIBUTION / 'analysis/admission_reference.py',
        ROOT / 'research/mission_clearance_reference_v1/metrics.py',
        ROOT / 'research/strong_reference_seed_transfer_v1/analysis/evaluate.py']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def assert_lock():
    parent_lock()
    lock = read(HERE / 'input_lock.json')
    assert lock['jobs'] == JOBS and lock['files'] == hashes()
    return lock


if __name__ == '__main__':
    assert not (HERE / 'input_lock.json').exists()
    previous = dict(Cpreview=verify_inventory(PARENT), attribution=verify_inventory(ATTRIBUTION))
    write(HERE / 'input_lock.json', dict(jobs=JOBS, files=hashes(), previous=previous))
    print(dict(locked=True, jobs=JOBS), flush=True)
