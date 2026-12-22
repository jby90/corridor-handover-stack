from pathlib import Path
import sys
from research.stopped_event_checkpoint_v1.seal import read, write, digest, verify_lock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'third_party/VMAS')]
from research.strong_reference_seed_transfer_v1.common import actor_record

JOBS = {name: dict(id=name, actor='actor_seed22', scene_seed=98134761,
    fault_seed=88134761, episodes=48, horizon=600, DASR_enabled=False,
    physical_gpu=gpu, prediction_horizon=12) for name, gpu in (('raw', 0), ('gated_hinge', 1))}


def source_paths():
    paths = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md']
    paths += [ROOT/'research'/p for p in (
        'causal_horizon_reference_v1/run_job.py', 'gradient_mpc_reference_v1/adapter.py',
        'gradient_mpc_reference_v1/controller.py', 'exit_gated_task_reference_v1/adapter.py',
        'exit_gated_task_reference_v1/controller.py', 'exit_gated_task_reference_v1/cost.py',
        'exit_gated_task_reference_v1/gate.py', 'mission_external_reference_v1/integration.py',
        'mission_external_reference_v1/design.py', 'mission_clearance_reference_v1/run.py',
        'mission_clearance_reference_v1/metrics.py', 'mppi_execution_reference_v1/adapter.py',
        'mppi_solver_diagnostic_v1/model.py', 'mppi_open_calibration_v1/controller.py',
        'innovation_feedback_reference_v1/evaluate.py')]
    actor = actor_record('actor_seed22')
    paths += [ROOT/actor['run']/'final_actor.pt']
    return paths


def hashes():
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in source_paths()}


def assert_lock():
    lock = read(HERE/'input_lock.json')
    assert lock['jobs'] == JOBS
    assert lock['files'] == hashes()
    from research.gradient_mpc_reference_v1.common import history, source_gate
    history()
    source_gate()
    actor_record('actor_seed22')
    return lock
