"""Independently verify the bounded audit's artifacts and exact algebra."""
from pathlib import Path
from fractions import Fraction as F
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest


if __name__=='__main__':
    audit=ROOT/'research/paired_residual_prior_art_external_v1'
    assert not (audit/'audit_freeze.json').exists()
    e=read(audit/'evidence.json')
    assert not e['conclusion']['independently_justified_non_subsumed_theorem_found']
    assert not e['conclusion']['single_paper_exact_combination_subsumption_proved']
    assert len(e['papers'])==5 and len(e['retrieval'])==5
    for rec in e['retrieval']:
        assert rec['status']=='downloaded_and_extracted'
        assert digest(audit/(rec['id']+'.pdf'))==rec['sha256']
        assert (audit/(rec['id']+'.txt')).stat().st_size>1000
    for key,h in e['local_evidence_sha256_at_validation'].items():
        assert digest(ROOT/key)==h,key
    a=[F(9,10),F(0)];r=[F(2,5),-F(2,5)]
    clip=lambda x:min(F(1),max(-F(1),x))
    delta=[clip(x+y)-clip(x) for x,y in zip(a,r)]
    assert sum(r)==0 and sum(delta)==-F(3,10) and r[0]+r[1]/2==F(1,5)
    files=[p for p in audit.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    write(audit/'audit_freeze.json',dict(complete=True,original_theory=False,new_theorem_found=False,
        partial_body_primary_papers=5,exact_algebra_new_theory=False,
        hashes={str(p.relative_to(ROOT)):digest(p) for p in files}))
    write(HERE/'prior_art_validation.json',dict(complete=True,audit_root=str(audit),
        audit_freeze_sha256=digest(audit/'audit_freeze.json'),primary_pdfs_checked=5,
        clipped_increment_sum_exact=str(sum(delta)),heterogeneous_gain_increment_sum_exact=str(r[0]+r[1]/2),
        original_theory=False,new_theorem_found=False,full_combination_subsumption_proved=False,
        audit_never_read_current_native_outcomes=True))
    print(dict(complete=True,primary_pdfs_checked=5,new_theorem_found=False),flush=True)
