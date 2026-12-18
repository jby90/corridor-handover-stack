"""Pin public upstream sources without changing the experimental environment."""
from pathlib import Path
import hashlib
import json
import urllib.request

HERE=Path(__file__).resolve().parent


def fetch(url):
    request=urllib.request.Request(url,headers={'User-Agent':'ResearchMPPIReference/1.0'})
    with urllib.request.urlopen(request,timeout=35) as response:
        return response.read()


if __name__=='__main__':
    out=HERE/'upstream';out.mkdir(exist_ok=False)
    api='https://api.github.com/repos/UM-ARM-Lab/pytorch_mppi/commits/master'
    metadata=json.loads(fetch(api))
    sha=metadata['sha'];assert len(sha)==40
    paths=['src/pytorch_mppi/mppi.py','src/pytorch_mppi/__init__.py','LICENSE.txt','pyproject.toml','README.md']
    records=[]
    for rel in paths:
        url=f'https://raw.githubusercontent.com/UM-ARM-Lab/pytorch_mppi/{sha}/{rel}'
        data=fetch(url);target=out/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        records.append(dict(path=rel,url=url,sha256=hashlib.sha256(data).hexdigest()))
    assert b'class MPPI_Batched' in (out/'src/pytorch_mppi/mppi.py').read_bytes()
    (HERE/'upstream_manifest.json').write_text(json.dumps(dict(repository='https://github.com/UM-ARM-Lab/pytorch_mppi',
        commit=sha,license='MIT',source_unmodified=True,records=records),indent=2)+'\n',encoding='utf-8')
    print(dict(commit=sha,files=len(records),core='MPPI_Batched'),flush=True)
