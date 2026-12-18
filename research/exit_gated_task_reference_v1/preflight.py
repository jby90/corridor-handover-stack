"""Device-local qualification with actual48world bytewise raw-prefix checks."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS')]


def main():
    p=argparse.ArgumentParser();p.add_argument('--physical-gpu',type=int,required=True)
    args=p.parse_args()
    out=HERE/f'preflight_gpu{args.physical_gpu}.json'
    if out.exists():raise FileExistsError(out)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS'))),
        PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    test=subprocess.run([sys.executable,'-X','utf8','-m','pytest','-q',str(HERE/'test_gate.py')],
        cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    attempt=len(list(HERE.glob(f'pytest_gpu{args.physical_gpu}_*.log')))+1
    (HERE/f'pytest_gpu{args.physical_gpu}_{attempt:02d}.log').write_text(test.stdout+test.stderr,encoding='utf-8')
    print(test.stdout+test.stderr,flush=True)
    assert test.returncode==0,'No native admission'
    from research.gradient_mpc_reference_v1.controller import Controller as Raw
    from research.exit_gated_task_reference_v1.controller import Controller
    from research.exit_gated_task_reference_v1.test_gate import same
    from research.mppi_transfer_reference_v1.common import selected_config
    from tcfm_mappo.scenario import Scenario
    from types import SimpleNamespace
    old=ROOT/'research/projection_cost_contract_v1'
    with np.load(old/'model_payloads.npz') as z:
        contexts=[{k:z[k][t].copy() for k in ('positions','velocities','queue','cache','gains','delays',
            'target','slots','nominal','hold_probability','sigma','wall_centers','wall_angles')} for t in (0,1)]
        archived_plans=z['selected_plan'][:2].copy()
    task_path=next((old/'runs/mppi/native_run/strongest_arm').glob('task_preserving*.npz'))
    with np.load(task_path) as z:commands=z['task_commands'][:,0].copy()
    templates=Scenario._base_templates(SimpleNamespace(n_agents=5,world=SimpleNamespace(device=torch.device('cpu'))),48)
    template=(torch.tensor(commands)[:,:,None,None]*templates).sum(1).numpy()
    for deadzone in (0.,1.):
        a=Controller(48,selected_config(),known_healthy=False);b=Raw(48,selected_config(),known_healthy=False)
        for t,c in enumerate(contexts):
            enriched=dict(c,task_template=template,task_gate=np.zeros(48,bool),task_deadzone=np.full(48,deadzone,np.float32))
            same(a.command(enriched)[0],b.command(c)[0])
            same(a.optimizer.U,b.optimizer.U);same(a.rng,b.rng)
            same(b.optimizer.U.reshape(48,4,12,5,2)[:,0],archived_plans[t])
            for key in a.refinements[-1]:same(a.refinements[-1][key],b.refinements[-1][key])
    a=Controller(48,selected_config(),known_healthy=False);b=Raw(48,selected_config(),known_healthy=False)
    mask=np.arange(48)%3==0
    for c in contexts:
        enriched=dict(c,task_template=template,task_gate=mask,task_deadzone=np.ones(48,np.float32))
        x=a.command(enriched)[0];y=b.command(c)[0]
        same(x[~mask],y[~mask]);same(a.rng,b.rng)
        same(a.optimizer.U.reshape(48,4,12,5,2)[~mask],b.optimizer.U.reshape(48,4,12,5,2)[~mask])
    result=dict(passed=True,physical_gpu=args.physical_gpu,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        device=torch.cuda.get_device_name(0),tests_passed=8,
        actual48_all_off_byte_identity_both_losses_two_calls=True,
        raw_plan_matches_archived_factual_payload=True,actual48_mixed_gate_inactive_rows_byte_exact=True,
        mixed_masks_are_controlled_unit_probes_not_deployment_inputs=True,
        own_source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in HERE.glob('*.py')},protocol_sha256=hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),
        original_theory=False,goal_achieved=False)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='own_source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
