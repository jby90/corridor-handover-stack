"""Truth is opened only after terminal jobs; never used by controller."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import load,read,write
from research.mppi_execution_reference_v1.revision import RUNS
from research.mission_clearance_reference_v1.metrics import active_mask


def main():
    assert all(r['terminal'] for r in read(RUNS/'results.json')['records'])
    results=[]
    for arm in ('identity','mppi'):
        records=load(RUNS/arm/'mpc_records_0.npz')
        folder=RUNS/arm/'native_run/strongest_arm'
        task=load(next(folder.glob('task_preserving*.npz')))
        # Only this posthoc process reads the true channel fields.
        truth=load(folder/'execution.npz')
        cache=np.concatenate((np.zeros_like(truth['delivered'][:,:1]),truth['delivered'][:,:-1]),axis=1).swapaxes(0,1)
        lower,upper=records['cache_lower'],records['cache_upper']
        violation=np.maximum(lower-cache,cache-upper).max(-1)
        known=records['known_healthy'].astype(bool)
        fault=((truth['gains']!=1)|(truth['delays']!=0)).swapaxes(0,1)
        active=active_mask(task['complete'])[2].T[:,:,None]
        results.append(dict(arm=arm,robot_frames=int(violation.size),
            cache_box_misses=int((violation>0).sum()),active_cache_box_misses=int(((violation>0)&active).sum()),
            maximum_cache_box_violation=float(np.maximum(violation,0).max()),
            false_known_healthy_robot_frames=int((known&fault).sum()),
            active_false_known_healthy_robot_frames=int((known&fault&active).sum()),
            known_healthy_robot_frames=int(known.sum()),
            point_gain_mean_absolute_error=float(np.abs(records['gains']-truth['gains'].swapaxes(0,1)).mean()),
            point_delay_mean_absolute_error=float(np.abs(records['delays']-truth['delays'].swapaxes(0,1)).mean())))
    write(HERE/'observer_audit.json',dict(complete=True,results=results,
        truth_only_in_terminal_posthoc_process=True,empirical_coverage_is_not_universal_certificate=True,
        controller_unchanged=True,original_theory=False))
    print(results,flush=True)


if __name__=='__main__':main()
