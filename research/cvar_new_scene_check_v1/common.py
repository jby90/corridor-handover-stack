from pathlib import Path
from research.stopped_event_checkpoint_v1.seal import read, write, digest, verify_inventory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODES = ('CVaR', 'nominal')


def jobs():
    return [dict(index=i, mode=mode, gpu=(i+j)%2, scene_seed=817530601+i,
        fault_seed=917530601+i, name=f'b{i}_{mode}') for i in range(8) for j, mode in enumerate(MODES)]


def verify():
    for relative, expected in read(HERE/'input_lock.json')['files'].items():
        assert digest(ROOT/relative) == expected, relative


def hashes():
    return read(HERE/'input_lock.json')['files']


if __name__ == '__main__':
    from research.stopped_event_checkpoint_v1.seal import tests
    assert not (HERE/'input_lock.json').exists()
    tests(HERE/'tests.xml', 5)
    parents = {name: verify_inventory(ROOT/'research'/name) for name in (
        'cvar_baseline_checkpoint_v1', 'scenario_cvar_native_pilot_v1',
        'scenario_cvar_numerical_runtime_v1', 'cvar_mechanism_ablation_v1')}
    deps = ['research/B_native_restoration_baseline_v1/native_run.py',
        'research/parameter_information_routing_v1/run.py',
        'research/native_admission_reference_v1/integration/native_runner.py',
        'research/scenario_cvar_filter_v1/risk.py', 'research/scenario_cvar_filter_v1/solver.py',
        'research/scenario_cvar_numerical_runtime_v1/solver.py',
        'research/scenario_cvar_native_pilot_v1/binding.py',
        'research/mission_external_reference_v1/design.py',
        'src/tcfm_mappo/heterogeneous_execution.py', 'third_party/VMAS/vmas/simulator/core.py']
    paths = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md', HERE/'tests.xml']+[ROOT/p for p in deps]
    write(HERE/'input_lock.json', dict(files={p.relative_to(ROOT).as_posix():digest(p) for p in paths},
        parents=parents, jobs=jobs(), intervention_start=0,
        bounded_seed_metadata_scan_found_no_prior_match=True,
        unrestricted_scan_completed=False, previous_goal_turn_classification='progress',
        original_theory=False, independent_superiority=False, goal_status='active'))
