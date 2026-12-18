"""Terminal behavior description without tuning or attributing a root cause."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import load,read,write
from research.mppi_execution_reference_v1.revision import RUNS,EVALUATION


def main():
    assert read(EVALUATION/'results.json')['complete']
    rows=[]
    for arm in ('identity','mppi'):
        folder=RUNS/arm/'native_run/strongest_arm'
        task=load(next(folder.glob('task_preserving*.npz')))
        command=load(RUNS/arm/'mpc_records_0.npz')
        center=task['positions'].mean(-2)
        stage=task['stage'][:,-1].astype(int)
        reached=task['reached'].astype(bool)
        initial=np.linalg.norm(task['waypoint_positions'][:,0]-center[:,0],axis=-1)
        final=np.linalg.norm(task['waypoint_positions'][np.arange(48),stage]-center[:,-1],axis=-1)
        rows.append(dict(arm=arm,final_stage_counts={str(int(s)):int((stage==s).sum()) for s in np.unique(stage)},
            episodes_ever_reached_a_waypoint=int(reached.any(1).sum()),
            initial_A_centroid_distance_mean=float(initial.mean()),
            final_current_target_centroid_distance_mean=float(final.mean()),
            final_reference_error_mean=float(task['reference_error'][:,-1].mean()),
            final_exact_task_error_mean=float(task['exact_error'][:,-1].mean()),
            mean_center_displacement=float(np.linalg.norm(center[:,-1]-center[:,0],axis=-1).mean()),
            mean_center_path_length=float(np.linalg.norm(np.diff(center,axis=1),axis=-1).sum(1).mean()),
            mean_command_norm_on_own_states={k:float(np.linalg.norm(command[k],axis=-1).mean()) for k in ('nominal','proposed','final')},
            finite_horizon_capped_calls=read(RUNS/arm/'cmr_horizon_caps.json')['capped_calls']))
    result=dict(complete=True,descriptive_own_arm_states_not_counterfactual_effect=True,
        control_parameters_unchanged=True,root_cause_established=False,rows=rows,
        interpretation='Zero contact with zero completion is not a successful safety-progress baseline. Cost scale, temperature, warm-start and interaction with CMR require separate calibration/ablation; none is established as the cause by these summaries.',
        original_theory=False)
    write(HERE/'behavior_audit.json',result)
    print(result,flush=True)


if __name__=='__main__':main()
