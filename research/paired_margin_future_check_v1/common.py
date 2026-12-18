from pathlib import Path
from dataclasses import replace
from research.stopped_event_checkpoint_v1.seal import read, write, digest, verify_inventory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLES = tuple(range(8, 16))
MILLIMETERS = (8, 18)


def adjusted(config, mm):
    assert config.clearance == .008 and mm in MILLIMETERS
    return replace(config, clearance=mm / 1000)


def jobs():
    return [dict(sample=s, mm=mm, gpu=(s + mm // 10) % 2,
                 name=f's{s}_m{mm}') for s in SAMPLES for mm in MILLIMETERS]


def verify():
    lock = read(HERE/'input_lock.json')
    for name, expected in lock['files'].items():
        assert digest(HERE/name) == expected, name
    for name, expected in lock['dependency_files'].items():
        assert digest(ROOT/name) == expected, name


if __name__ == '__main__':
    from research.stopped_event_checkpoint_v1.seal import tests
    assert not (HERE/'input_lock.json').exists()
    tests(HERE/'tests.xml', 7)
    parents = {name: verify_inventory(ROOT/'research'/name) for name in (
        'paired_risk_margin_checkpoint_v1', 'paired_risk_margin_reference_v1',
        'current_policy_pair_pilot_v1')}
    files = {p.name: digest(p) for p in list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md', HERE/'tests.xml']}
    dependencies = ['research/current_policy_pair_pilot_v1/worker.py',
        'research/current_policy_pair_pilot_v1/streams.py',
        'research/physical_clearance_audit_v1/geometry.py']
    write(HERE/'input_lock.json', dict(files=files, parents=parents, jobs=jobs(),
        dependency_files={name: digest(ROOT/name) for name in dependencies},
        root=49, optimizer_refinements=8, samples=SAMPLES, max_processes=4,
        previous_goal_turn_classification='progress', original_theory=False))
