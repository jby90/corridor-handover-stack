from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest,load
from research.mppi_transfer_reference_v1.common import history as older_history,selected_config


def history():
    older_history()
    for name in ('mppi_transfer_reference_v1','mppi_transfer_C_diagnostic_v1'):
        for key,expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key


def source_gate():
    approved=read(HERE/'approved_preflight.json');result=ROOT/approved['result'];lock=ROOT/approved['source_lock']
    assert read(result)['passed'] and digest(result)==approved['result_sha256']
    for key,expected in read(lock).items():assert digest(ROOT/key)==expected,key
    return result,lock


def queries():return [(e,t) for e in (0,1,39) for t in (0,240,480,560)]
