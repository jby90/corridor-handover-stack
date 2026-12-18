from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS')]
JOBS={
    'actor_seed33':dict(id='actor_seed33',actor='actor_seed33',scene_seed=10429273,
        fault_seed=20429273,episodes=48,horizon=600,DASR_enabled=False,physical_gpu=0),
    'actor_seed11':dict(id='actor_seed11',actor='actor_seed11',scene_seed=10429373,
        fault_seed=20429373,episodes=48,horizon=600,DASR_enabled=False,physical_gpu=1),
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def own_hashes():
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(HERE.iterdir())
        if p.suffix in ('.py','.md')}


def actor_record(label):
    actors=read(ROOT/'research/mission_external_reference_v1/manifest.json')['actors']
    actor=next(a for a in actors if a['label']==label)
    assert digest(ROOT/actor['run']/'final_actor.pt')==actor['actor_sha256']
    return actor
