from pathlib import Path

from research.stopped_event_checkpoint_v1.seal import ROOT,read,write,digest,verify_inventory
from research.native_admission_reference_v1.common import assert_lock as parent_lock
from research.fresh_scenario_control_reference_v1.common import assert_lock as fresh_lock

HERE = Path(__file__).resolve().parent
NATIVE = ROOT/'research/native_admission_reference_v1'
FRESH = ROOT/'research/fresh_scenario_control_reference_v1'
RAW = NATIVE/'runs/unchanged/runs/raw'
JOBS = {name:dict(id=name,actor='actor_seed22',scene_seed=31415926,fault_seed=27182818,
    episodes=6,horizon=600,DASR_enabled=False,prediction_horizon=12,physical_gpu=gpu)
    for name,gpu in (('plain992',0),('validated992',1))}


def hashes():
    paths = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md',NATIVE/'inventory.json',FRESH/'inventory.json']
    paths += [ROOT/p for p in read(NATIVE/'input_lock.json')['files']]
    paths += [ROOT/p for p in read(NATIVE/'integration/input_lock.json')]
    paths += [ROOT/p for p in read(FRESH/'input_lock.json')['files']]
    paths += [ROOT/'research/admission_solver_state_v1/playback/unchanged/public_contexts.npz',
        RAW/'capture_bridge_trace.npz',RAW/'refinement.npz']
    for name in ('admission_optimizer_quality_v1','admission_cost_tail_attribution_v1'):
        paths += [ROOT/'research'/name/'inventory.json']
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def verify():
    parent_lock()
    fresh_lock()
    lock = read(HERE/'input_lock.json')
    assert lock['jobs']==JOBS and lock['files']==hashes()


if __name__ == '__main__':
    assert not (HERE/'input_lock.json').exists()
    previous = {p.name:verify_inventory(p) for p in (NATIVE,FRESH,
        ROOT/'research/admission_optimizer_quality_v1',ROOT/'research/admission_cost_tail_attribution_v1')}
    write(HERE/'input_lock.json',dict(jobs=JOBS,files=hashes(),previous=previous))
    print(dict(locked=True,jobs=JOBS),flush=True)
