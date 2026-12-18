from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent.parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.strong_reference_seed_transfer_v1.common import write,digest
from research.strong_reference_seed_transfer_v1.analysis.profile import attribution
from research.mission_clearance_reference_v1.metrics import evaluate,active_mask


if __name__=='__main__':
    out=HERE/'old_actor22_profile_independent.json'
    assert not out.exists()
    folder=ROOT/'research/projection_cost_contract_v1/runs/mppi/native_run/strongest_arm'
    hashes={str(p.relative_to(ROOT)):digest(p) for p in folder.glob('*.npz')}
    current=evaluate(folder)
    profile=attribution(current[1],current[2],active_mask(current[1]['complete'])[2])
    for p,h in hashes.items():assert digest(ROOT/p)==h
    write(out,dict(canonical=current[0],profile=profile,input_sha256=hashes,
        new_missions=0,source='old consumed actor22 strong cohort',original_theory=False))
    print(dict(saved=str(out),original_events_exact=profile['original_events_exact']))
