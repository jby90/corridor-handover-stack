from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,load,digest
from research.mppi_solver_diagnostic_v1.common import history as older_history,selected_config

ARMS={'refine_J':0.,'refine_prior':.125}


def history():
    older_history()
    for name in ('mppi_solver_diagnostic_v1','mppi_solver_interpretation_v1'):
        for key,expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key


def source_gate():
    approved=read(HERE/'approved_preflight.json');result=ROOT/approved['result'];lock=ROOT/approved['source_lock']
    assert read(result)['passed'] and digest(result)==approved['result_sha256']
    for key,expected in read(lock).items():assert digest(ROOT/key)==expected,key
    return result,lock


def native_root(arm):return HERE/'runs'/arm/'runs/mppi/native_run'
