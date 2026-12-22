from pathlib import Path

from research.public_model_validation_native_v1.common import (
    HERE as PARENT, ROOT, hashes as parent_hashes, verify as parent_verify, read, write, digest,
)
from research.stopped_event_checkpoint_v1.seal import verify_inventory

HERE = Path(__file__).resolve().parent
BASELINE = PARENT/'runs/plain992'
JOBS = {name: dict(id=name, actor='actor_seed22', scene_seed=31415926, fault_seed=27182818,
    episodes=6, horizon=600, DASR_enabled=False, prediction_horizon=12, physical_gpu=gpu)
    for name, gpu in (('reproduced', 0), ('cold40', 0), ('full600', 1))}


def hashes():
    paths = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md', PARENT/'inventory.json',
        ROOT/'research/feedback_unified_geometry_interpretation_v1/inventory.json',
        ROOT/'research/cold_start_model_error_screen_v1/inventory.json']
    paths += [ROOT/p for p in read(PARENT/'input_lock.json')['files']]
    paths += [PARENT/name for name in ('controller.py', 'run_job.py', 'preflight_gpu0.json', 'preflight_gpu1.json')]
    paths += [ROOT/'src/tcfm_mappo'/name for name in
        ('delay_lead_ablation.py', 'delay_lead_compensation.py', 'predictive_delay_safety.py',
         'heterogeneous_execution.py', 'reference_comparison.py')]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify():
    parent_verify()
    assert read(HERE/'input_lock.json')['files'] == hashes()
    for gpu in (0, 1):
        gate = read(PARENT/f'preflight_gpu{gpu}.json')
        assert gate['passed'] and gate['files'] == parent_hashes()


def verify_gate():
    gate = read(HERE/'baseline_gate.json')
    assert gate['passed'] and gate['old_arrays_exact']
    assert gate['input_lock_sha256'] == digest(HERE/'input_lock.json')
    for name, expected in gate['files'].items():
        assert digest(ROOT/name) == expected


if __name__ == '__main__':
    assert not (HERE/'input_lock.json').exists()
    parent_verify()
    previous = {p.name: verify_inventory(p) for p in
        (PARENT, ROOT/'research/cold_start_model_error_screen_v1',
         ROOT/'research/feedback_unified_geometry_interpretation_v1')}
    write(HERE/'input_lock.json', dict(files=hashes(), jobs=JOBS, previous=previous,
        previous_goal_turn_classification='progress', all_arms_frozen_before_outcomes=True))
    print(dict(locked=True, jobs=JOBS), flush=True)
