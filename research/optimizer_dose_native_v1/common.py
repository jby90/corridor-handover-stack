from pathlib import Path
from research.stopped_event_checkpoint_v1.seal import read, write, digest
from research.B_native_restoration_baseline_v1.common import verify as parent_verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT/'research/B_native_restoration_baseline_v1'
DOSES = (8, 4, 16)


def arm(dose):
    assert dose in DOSES
    return HERE/f'steps{dose}'/'source_reproduced'


def native(dose):
    return arm(dose)/'runs/neither'


def hashes():
    files = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md', SOURCE/'inventory.json',
        ROOT/'research/restoration_native_checkpoint_v1/inventory.json']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def verify():
    parent_verify()
    assert read(HERE/'input_lock.json')['files'] == hashes()


def gate():
    result = read(HERE/'reproduction_gate.json')
    assert result['passed'] and result['archive_comparisons'] == 23
    for path, expected in result['files'].items():
        assert digest(HERE/path) == expected
