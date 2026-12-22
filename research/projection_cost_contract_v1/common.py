from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_component_reference_v1.common import history as prior_history,read,write,load,digest,selected_config


def history():
    prior_history()
    for name in ('gradient_component_reference_v1','gradient_component_interpretation_v1'):
        for key,expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key


def source_gate():
    approved=read(HERE/'approved_preflight.json');result=ROOT/approved['result'];lock=ROOT/approved['source_lock']
    assert read(result)['passed'] and digest(result)==approved['result_sha256']
    for key,expected in read(lock).items():assert digest(ROOT/key)==expected,key
    return result,lock


OLD=ROOT/'research/gradient_mpc_reference_v1/runs/refine_J/runs/mppi'
