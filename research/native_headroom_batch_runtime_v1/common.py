from pathlib import Path
from unittest.mock import patch
from research.native_headroom_check_v1 import common as original
from research.stopped_event_checkpoint_v1.seal import read,write,digest,verify_inventory,tests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREVIOUS=ROOT/'research/native_headroom_check_v1'
MODES=original.MODES
jobs=original.jobs
load=original.load


def linked(item):
    return item['index']==0 and item['mode']=='CVaR'


def output(item):
    return (PREVIOUS if linked(item) else HERE)/'runs'/item['name']


def folder(item):
    root=output(item)
    return root/'source_reproduced/runs/neither/native_run/strongest_arm' if item['mode']=='CVaR' else root/'native_run/strongest_arm'


def pair_inputs(items):
    with patch.object(original,'folder',folder):
        return original.pair_inputs(items)


def verify():
    for relative,expected in read(HERE/'input_lock.json')['files'].items():
        assert digest(ROOT/relative)==expected,relative


def hashes():
    return read(HERE/'input_lock.json')['files']


def main():
    assert not (HERE/'input_lock.json').exists()
    parent=verify_inventory(PREVIOUS)
    assert read(PREVIOUS/'driver_status.json')['terminal']
    kept=next(j for j in jobs() if linked(j))
    assert read(output(kept)/'result.json')['complete']
    tests(HERE/'tests.xml',3)
    tests(PREVIOUS/'tests.xml',11)
    for gpu in (0,1):
        qualification=read(PREVIOUS/f'preflight_gpu{gpu}.json')
        assert qualification['passed']
        write(HERE/f'preflight_gpu{gpu}.json',dict(**qualification,
            reused_not_fresh=True,source=(PREVIOUS/f'preflight_gpu{gpu}.json').relative_to(ROOT).as_posix()))
    files=dict(read(PREVIOUS/'input_lock.json')['files'])
    paths=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md',HERE/'tests.xml',
        HERE/'TEST_IMPORT_NOTE.md',PREVIOUS/'inventory.json',PREVIOUS/'status.json',
        ROOT/'research/mission_clearance_reference_v1/run.py']
    paths.extend(HERE/f'preflight_gpu{g}.json' for g in (0,1))
    files.update({p.relative_to(ROOT).as_posix():digest(p) for p in paths})
    write(HERE/'input_lock.json',dict(files=files,parent=parent,jobs=jobs(),
        linked_job=kept['name'],new_jobs=15,fresh_unit_tests=3,reused_unit_tests=11,
        algorithm_changes=False,original_theory=False,goal_achieved=False))
    verify()
    print(dict(locked=True,new_jobs=15,linked_job=kept['name']),flush=True)


if __name__=='__main__':
    main()
