from pathlib import Path
import hashlib
from research.stopped_event_checkpoint_v1.seal import read, write, digest, verify_inventory
from research.current_policy_restart_v1.common import REFERENCE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROOTS = (49, 204)
SAMPLES = 8


def seed(root, sample):
    raw = f'current-policy-pair-pilot-v1|root={root}|sample={sample}|physical'
    return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], 'little') % (2**63-1)


def case(root, sample, dose):
    return HERE/'cases'/f'r{root}_s{sample}_d{dose}'


def job(root, part, mode='pilot', sample=0, dose=4):
    label = f'pilot_r{root}_p{part}' if mode == 'pilot' else f'direct_r{root}_s{sample}_d{dose}'
    return HERE/'jobs'/label


def hashes():
    paths = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md', HERE/'tests.xml',
        ROOT/'research/current_policy_restart_checkpoint_v1/inventory.json',
        ROOT/'research/current_policy_restart_v1/clone.py',
        ROOT/'research/current_policy_restart_runtime_v1/inventory.json',
        REFERENCE.parent.parent/'tests.xml', ROOT/'src/tcfm_mappo/heterogeneous_execution.py']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify():
    assert read(HERE/'input_lock.json')['files'] == hashes()


if __name__ == '__main__':
    from research.stopped_event_checkpoint_v1.seal import tests
    assert not (HERE/'input_lock.json').exists()
    tests(HERE/'tests.xml', 3)
    parents = {name: verify_inventory(ROOT/'research'/name) for name in (
        'current_policy_restart_checkpoint_v1', 'current_policy_restart_v1',
        'current_policy_restart_runtime_v1', 'optimizer_dose_native_v1')}
    write(HERE/'input_lock.json', dict(files=hashes(), parents=parents,
        roots=ROOTS, samples=SAMPLES, seeds={str(r): [seed(r, s) for s in range(SAMPLES)] for r in ROOTS},
        original_theory=False, goal_status='active', previous_goal_turn_classification='progress'))
    print(dict(locked=True, roots=ROOTS, samples=SAMPLES), flush=True)
