from pathlib import Path
import numpy as np
from research.stopped_event_checkpoint_v1.seal import read,write,digest,verify_inventory,tests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MODES=('raw','gated_hinge','gated_exact','CVaR')


def jobs():
    return [dict(index=b,mode=mode,gpu=(b+j)%2,scene_seed=827530901+b,
        fault_seed=927530901+b,name=f'b{b}_{mode}') for b in range(4) for j,mode in enumerate(MODES)]


def folder(item):
    out=HERE/'runs'/item['name']
    return out/'source_reproduced/runs/neither/native_run/strongest_arm' if item['mode']=='CVaR' else out/'native_run/strongest_arm'


def load(path):
    with np.load(path) as z:
        return {k:z[k] for k in z.files}


def pair_inputs(items):
    anchor=None
    for item in items:
        root=folder(item)
        task=load(next(root.glob('task_preserving*.npz')))
        walls=load(root/'actual_walls.npz')
        execution=load(root/'execution.npz')
        current=(task,walls,execution)
        if anchor is None:
            anchor=current
            continue
        for key in ('waypoint_positions','task_commands'):
            np.testing.assert_array_equal(task[key],anchor[0][key])
        np.testing.assert_array_equal(task['positions'][:,0],anchor[0]['positions'][:,0])
        for key in walls:
            np.testing.assert_array_equal(walls[key],anchor[1][key])
        for key in ('gains','delays','held','noise'):
            np.testing.assert_array_equal(execution[key],anchor[2][key])
    return True


def verify():
    for path,expected in read(HERE/'input_lock.json')['files'].items():
        assert digest(ROOT/path)==expected,path


def hashes():
    return read(HERE/'input_lock.json')['files']


def legacy(folder):
    value=read(folder/'inventory.json')
    if 'files' in value:
        return verify_inventory(folder)
    for path,expected in value['hashes'].items():
        assert digest(ROOT/path)==expected,path
    return dict(payloads=len(value['hashes']),inventory_sha256=digest(folder/'inventory.json'))


if __name__=='__main__':
    assert not (HERE/'input_lock.json').exists()
    tests(HERE/'tests.xml',11)
    parents={name:legacy(ROOT/'research'/name) for name in
        ('cvar_fallback_boundary_checkpoint_v1','cvar_new_scene_check_v1','exit_gated_task_reference_v1')}
    deps=['gradient_mpc_reference_v1/controller.py','mppi_open_calibration_v1/controller.py',
        'mppi_execution_reference_v1/adapter.py','mppi_execution_reference_v1/model.py',
        'exit_gated_task_reference_v1/adapter.py','exit_gated_task_reference_v1/controller.py',
        'exit_gated_task_reference_v1/cost.py','exit_gated_task_reference_v1/gate.py',
        'cvar_new_scene_check_v1/run.py','mission_external_reference_v1/integration.py',
        'mission_external_reference_v1/design.py','strong_reference_seed_transfer_v1/run_job.py']
    paths=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md',HERE/'tests.xml']+[
        ROOT/'research'/p for p in deps]+[ROOT/'research/projection_cost_contract_v1/model_payloads.npz']
    write(HERE/'input_lock.json',dict(files={p.relative_to(ROOT).as_posix():digest(p) for p in paths},
        parents=parents,jobs=jobs(),bounded_seed_metadata_no_match=True,exhaustive_seed_scan=False,
        original_theory=False,goal_achieved=False))
