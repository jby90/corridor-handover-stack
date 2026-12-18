from pathlib import Path

from research.cold_start_parameter_information_v1.common import (
    HERE as SOURCE, ROOT, verify as parent_verify, verify_gate as parent_gate, read, write, digest,
)
from research.stopped_event_checkpoint_v1.seal import verify_inventory

HERE = Path(__file__).resolve().parent
FACTORS = dict(neither=(False, False), both=(True, True), upstream=(True, False), predictor=(False, True))
JOBS = {name: dict(id=name, actor='actor_seed22', scene_seed=31415926, fault_seed=27182818,
    episodes=6, horizon=600, DASR_enabled=False, prediction_horizon=12, physical_gpu=gpu)
    for name, gpu in (('neither', 0), ('both', 1), ('upstream', 0), ('predictor', 1))}


def save_rows(folder, name, rows):
    import numpy as np
    if rows:
        assert all(set(r) == set(rows[0]) for r in rows)
        np.savez_compressed(folder/(name+'.npz'), **{k: np.stack([r[k] for r in rows]) for k in rows[0]})


def hashes():
    paths = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md', SOURCE/'inventory.json',
        ROOT/'research/parameter_information_interpretation_v1/inventory.json',
        ROOT/'research/public_lagged_model_reference_v1/inventory.json',
        SOURCE/'information.py', SOURCE/'audit.py', SOURCE/'baseline_gate.py']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify():
    parent_verify()
    parent_gate()
    assert read(HERE/'input_lock.json')['files'] == hashes()


def verify_gate():
    gate = read(HERE/'reproduction_gate.json')
    assert gate['passed'] and gate['input_lock_sha256'] == digest(HERE/'input_lock.json')
    for name, expected in gate['files'].items():
        assert digest(ROOT/name) == expected


if __name__ == '__main__':
    assert not (HERE/'input_lock.json').exists()
    parent_verify()
    parent_gate()
    previous = {p.name: verify_inventory(p) for p in
        (SOURCE, ROOT/'research/parameter_information_interpretation_v1',
         ROOT/'research/public_lagged_model_reference_v1')}
    write(HERE/'input_lock.json', dict(files=hashes(), jobs=JOBS, factors=FACTORS,
        previous=previous, previous_goal_turn_classification='progress', diagnostic_NOT_theory=True))
    print(dict(locked=True, jobs=JOBS), flush=True)
