"""Retry public raw fetch using a git-ls-remote verified commit, not API tokens."""
from pathlib import Path
import hashlib
import json
import urllib.request

HERE=Path(__file__).resolve().parent
SHA='e04a569cd4215e705f9013145c496fc59cb25ed6'


if __name__=='__main__':
    out=HERE/'upstream_retry2';out.mkdir(exist_ok=False)
    paths=['src/pytorch_mppi/mppi.py','src/pytorch_mppi/__init__.py','LICENSE.txt','pyproject.toml','README.md']
    records=[]
    for rel in paths:
        url=f'https://raw.githubusercontent.com/UM-ARM-Lab/pytorch_mppi/{SHA}/{rel}'
        req=urllib.request.Request(url,headers={'User-Agent':'ResearchMPPIReference/1.0'})
        with urllib.request.urlopen(req,timeout=35) as response:data=response.read()
        target=out/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        records.append(dict(path=rel,url=url,sha256=hashlib.sha256(data).hexdigest()))
    assert b'class MPPI_Batched' in (out/'src/pytorch_mppi/mppi.py').read_bytes()
    (HERE/'upstream_manifest.json').write_text(json.dumps(dict(repository='https://github.com/UM-ARM-Lab/pytorch_mppi',
        commit=SHA,commit_source='git ls-remote refs/heads/master',directory='upstream_retry2',license='MIT',
        source_unmodified=True,dependency='arm-pytorch-utilities0.5.0 pure-python wheel,stage/.deps only',records=records),indent=2)+'\n',encoding='utf-8')
    print(dict(commit=SHA,files=len(records)),flush=True)
