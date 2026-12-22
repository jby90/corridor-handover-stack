"""Retain and explain endpoint discrepancies without modifying the fixed census."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import digest
from research.native_prediction_attribution_v1.algebra import affine_next
from research.source_native_semantics_v1.census import active_mask, load_fields


def clamped_endpoint(p, v, force, *, half_extent=3.):
    p, v, force = (np.asarray(x,np.float32).copy() for x in (p,v,force))
    v *= np.float32(.75)
    delta = np.float32(.1/3)
    for _ in range(3):
        v += force*delta
        p = np.clip(p+v*delta,-half_extent,half_extent)
    return p, v


if __name__ == '__main__':
    out = HERE/'boundary_followup'
    out.mkdir(exist_ok=False)
    jobs_path = ROOT/'research/mission_external_reference_v1/manifest.json'
    jobs = json.loads(jobs_path.read_text(encoding='utf-8'))['jobs']
    sources = [Path(__file__),HERE/'BOUNDARY_FOLLOWUP.md',HERE/'census.py',HERE/'census/results.json',
               ROOT/'third_party/VMAS/vmas/simulator/core.py',ROOT/'src/tcfm_mappo/scenario.py',jobs_path]
    for job in jobs:
        base = ROOT/'research/mission_external_reference_v1/runs'/job['id']/'native_run/strongest_arm'
        sources += [base/'execution.npz',base/'native_substeps.npz',
                    ROOT/'research/execution_guarantee_contract_v1/audit'/job['id']/'causal_state.npz']
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in sources}
    (out/'source_lock.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
    summaries, exceptions = [], []
    for job in jobs:
        base = ROOT/'research/mission_external_reference_v1/runs'/job['id']/'native_run/strongest_arm'
        truth = load_fields(base/'execution.npz',('delivered',))
        data = load_fields(ROOT/'research/execution_guarantee_contract_v1/audit'/job['id']/'causal_state.npz',
                           ('before_position','before_velocity','after_position','after_velocity','complete'))
        contacts = load_fields(base/'native_substeps.npz',('contact',))['contact'].any(-1)
        first = active_mask(data['complete'])
        p0,v0 = affine_next(data['before_position'],data['before_velocity'],truth['delivered'])
        p1,v1 = clamped_endpoint(data['before_position'],data['before_velocity'],truth['delivered'])
        e0 = np.maximum(np.max(np.abs(p0-data['after_position']),-1),np.max(np.abs(v0-data['after_velocity']),-1))
        ep = np.max(np.abs(p1-data['after_position']),-1)
        ev = np.max(np.abs(v1-data['after_velocity']),-1)
        bad = (ep>1e-5)|(ev>1e-5)
        for e,t,r in np.argwhere(e0>1e-5):
            exceptions.append({'job':job['id'],'episode':int(e),'frame':int(t),'robot':int(r),
                               'original_task_active':bool(first[e,t]),'native_contact_in_frame':bool(contacts[e,t]),
                               'original_error':float(e0[e,t,r]),'corrected_position_error':float(ep[e,t,r]),
                               'corrected_velocity_error':float(ev[e,t,r]),
                               'explained_at_fixed_tolerance':not bool(bad[e,t,r])})
        summaries.append({'job':job['id'],'original_bad':int((e0>1e-5).sum()),
                          'corrected_bad':int(bad.sum()),'corrected_active_bad':int((bad&first[...,None]).sum()),
                          'corrected_bad_without_native_contact':int((bad&~contacts[...,None]).sum()),
                          'max_noncontact_position_error':float(ep[~contacts].max(initial=0)),
                          'max_noncontact_velocity_error':float(ev[~contacts].max(initial=0))})
    assert hashes == {str(p.relative_to(ROOT)):digest(p) for p in sources}
    result = {'complete':True,'rows':summaries,'all_original_exceptions':exceptions,
              'contact_free_speed_bound':.75*.8+.1*np.sqrt(2),'speed_limit':.8,
              'no_new_controller_or_theory':True,'explanatory_posthoc_followup':True}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'complete':True,'rows':summaries,'exceptions_retained':len(exceptions)}),flush=True)
