from pathlib import Path
from dataclasses import asdict
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.mppi_open_calibration_v1.preflight import history as older_history
from research.mppi_open_calibration_v1.controller import Config


def history():
    older_history()
    for key,expected in read(ROOT/'research/mppi_open_calibration_v1/stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected,key


def selected_config():
    selected=read(ROOT/'research/mppi_open_calibration_v1/results.json')['selected']
    assert selected is not None
    config=Config(samples=selected['config']['samples'],temperature=selected['config']['temperature'])
    assert config.samples==1024 and config.temperature==.01 and config.seed==917501
    return config


def source_gate():
    approved=read(HERE/'approved_preflight.json')
    result=ROOT/approved['result'];lock=ROOT/approved['source_lock']
    assert read(result)['passed'] and digest(result)==approved['result_sha256']
    for key,expected in read(lock).items():assert digest(ROOT/key)==expected,key
    return result,lock
