from pathlib import Path
import sys
from research.stopped_event_checkpoint_v1.seal import read, write, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'third_party/VMAS')]
from research.strong_reference_seed_transfer_v1.common import actor_record

JOBS = {name: dict(id=name, actor='actor_seed22', scene_seed=scene, fault_seed=fault,
    episodes=48, horizon=600, DASR_enabled=False, physical_gpu=gpu, prediction_horizon=12)
    for name, scene, fault, gpu in (('old', 10429173, 20429173, 0), ('new', 98134761, 88134761, 1))}


def hashes():
    paths = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md']
    paths += [ROOT/'research'/p for p in (
        'fresh_strong_reference_diagnostic_v1/run_job.py', 'gradient_mpc_reference_v1/adapter.py',
        'gradient_mpc_reference_v1/controller.py', 'mission_external_reference_v1/integration.py',
        'mission_clearance_reference_v1/run.py', 'mission_soft_restore_reference_v1/solver.py',
        'coarsened_likelihood_reference_v1/observer.py', 'coarsened_likelihood_reference_v1/qualified_observer.py',
        'mppi_execution_reference_v1/adapter.py', 'mppi_solver_diagnostic_v1/model.py',
        'mppi_open_calibration_v1/controller.py')]
    actor = actor_record('actor_seed22')
    paths.append(ROOT/actor['run']/'final_actor.pt')
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def assert_lock():
    lock = read(HERE/'input_lock.json')
    assert lock['jobs'] == JOBS and lock['files'] == hashes()
    from research.gradient_mpc_reference_v1.common import history, source_gate
    history()
    source_gate()
    actor_record('actor_seed22')
    return lock
