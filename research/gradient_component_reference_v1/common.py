from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_mpc_reference_v1.common import read,write,load,digest,selected_config
from research.execution_frontier_body_repair_v1.finalize import check_history

ARMS={
    'selection_only':dict(selection=True,gradient=False,feedback=True),
    'gradient_only':dict(selection=False,gradient=True,feedback=True),
    'no_refined_feedback':dict(selection=True,gradient=True,feedback=False),
}


def history():
    check_history()
    stage=ROOT/'research/execution_frontier_body_repair_v1'
    for key,expected in read(stage/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==expected,key
    for key,expected in read(stage/'primary_hashes.json').items():assert digest(ROOT/key)==expected,key


def source_gate():
    approved=read(HERE/'approved_preflight.json');result=ROOT/approved['result'];lock=ROOT/approved['source_lock']
    assert read(result)['passed'] and digest(result)==approved['result_sha256']
    for key,expected in read(lock).items():assert digest(ROOT/key)==expected,key
    return result,lock


def native_root(arm):return HERE/'runs'/arm/'runs/mppi/native_run'
