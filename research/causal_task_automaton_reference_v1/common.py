from dataclasses import replace
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'third_party/VMAS')]
from research.strong_reference_seed_transfer_v1.common import read, write, digest
from research.mppi_transfer_reference_v1.common import selected_config

JOBS = {
    'locked_h24': dict(id='locked_h24', actor='actor_seed22', scene_seed=10429173,
        fault_seed=20429173, episodes=48, horizon=600, DASR_enabled=False,
        physical_gpu=0, prediction_horizon=24, advance=False),
    'advance_h24': dict(id='advance_h24', actor='actor_seed22', scene_seed=10429173,
        fault_seed=20429173, episodes=48, horizon=600, DASR_enabled=False,
        physical_gpu=1, prediction_horizon=24, advance=True),
}
REFERENCES = dict(
    raw22='research/projection_cost_contract_v1/runs/mppi/native_run/strongest_arm',
    gated_hinge='research/exit_gated_task_reference_v1/runs/gated_hinge/runs/mppi/native_run/strongest_arm',
    gated_exact='research/exit_gated_task_reference_v1/runs/gated_exact/runs/mppi/native_run/strongest_arm',
    cv_h24='research/causal_horizon_reference_v1/runs/h24/native_run/strongest_arm',
    ca_h12='research/causal_forecast_mission_v2/runs/ca_h12/native_run/strongest_arm')


def load(path):
    import numpy as np
    with np.load(path) as z:
        return {key: z[key].copy() for key in z.files}


def config(horizon):
    assert horizon == 24
    return replace(selected_config(), horizon=24)


def own_hashes():
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in
            sorted(list(HERE.glob('*.py')) + [HERE / 'PROTOCOL.md'])}


def dependencies():
    names = (
        'research/mppi_execution_reference_v1/controller.py',
        'research/mppi_execution_reference_v1/model.py',
        'research/mppi_execution_reference_v1/adapter.py',
        'research/mppi_execution_reference_v1/upstream_retry2/src/pytorch_mppi/mppi.py',
        'research/causal_horizon_reference_v1/run_job.py',
        'research/causal_horizon_reference_v1/controller.py',
        'src/tcfm_mappo/reference_comparison.py', 'src/tcfm_mappo/reference_benchmark.py',
        'src/tcfm_mappo/task_preserving_dynamic.py', 'src/tcfm_mappo/scenario.py',
        'research/mission_clearance_reference_v1/run.py',
        'research/canonical_contact_reference_v1/kernel.py',
        'research/full_pair_physics_reference_v1/eligibility.py',
        'third_party/VMAS/vmas/simulator/core.py',
    )
    paths = [ROOT / name for name in names]
    for relative in ('research/public_cache_mission_reference_v1',
                     'research/public_velocity_cache_audit_v1',
                     'research/theory_reframe_checkpoint_v1',
                     'ideaspark_run/hidden-actuation-mode-safety'):
        folder = ROOT / relative
        for name, expected in read(folder / 'inventory.json')['files'].items():
            assert digest(folder / name) == expected, (relative, name)
            paths.append(folder / name)
        paths.append(folder / 'inventory.json')
    for relative in REFERENCES.values():
        paths.extend((ROOT / relative).glob('*.npz'))
    raw = ROOT / 'research/projection_cost_contract_v1/runs/mppi'
    records = list(raw.glob('mpc_records*.npz'))
    assert len(records) == 1
    paths.extend(records)
    paths.append(raw / 'native_run/hook_commands.npz')
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(paths))}


def assert_lock():
    lock = read(HERE / 'input_lock.json')
    assert lock['source_sha256'] == own_hashes()
    for name, expected in lock['dependency_sha256'].items():
        assert digest(ROOT / name) == expected, name
    return lock
