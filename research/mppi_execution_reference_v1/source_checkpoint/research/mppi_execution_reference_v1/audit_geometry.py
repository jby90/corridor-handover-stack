"""Posthoc cost-only crosscheck; no controls or future observations enter jobs."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import load,read,write
from research.mppi_execution_reference_v1.model import RolloutModel
from research.mppi_execution_reference_v1.revision import RUNS
from research.mission_obstruction_audit_v1.geometry import padded_gaps


def main():
    assert all(r['terminal'] for r in read(RUNS/'results.json')['records'])
    frames=np.array([0,8,120,160,161,400])
    results=[]
    for arm in ('identity','mppi'):
        folder=RUNS/arm/'native_run/strongest_arm'
        task=load(next(folder.glob('task_preserving*.npz')))
        native=load(folder/'native_substeps.npz');walls=load(folder/'actual_walls.npz')
        p=task['positions'][:,frames+1].reshape(-1,5,2)
        sub=native['positions'][:,frames].reshape(-1,3,5,2)
        centers=np.stack((walls['centers'][:,frames],walls['centers'][:,frames+1]),axis=2).reshape(-1,2,4,2)
        angles=np.stack((walls['angles'][:,frames],walls['angles'][:,frames+1]),axis=2).reshape(-1,2,4)
        count=len(p)
        context=dict(positions=p,velocities=np.zeros_like(p),cache=np.zeros_like(p),
            queue=np.zeros((count,5,3,2),np.float32),gains=np.ones((count,5)),delays=np.zeros((count,5)),
            target=np.zeros((count,2)),slots=np.zeros_like(p),nominal=np.zeros_like(p),
            hold_probability=np.zeros((count,5)),sigma=np.zeros((count,5)),
            wall_centers=centers,wall_angles=angles)
        model=RolloutModel(count,1,1,1,'cpu');state=model.prepare(context)
        model.last_positions=torch.as_tensor(sub)
        computed=model.raw_cost(state,torch.zeros(count,10),0).numpy().astype(float)
        points=np.concatenate((sub,p[:,None]),axis=1)
        wall_nodes=centers[:,[0,0,0,1]];angle_nodes=angles[:,[0,0,0,1]]
        _,gap=padded_gaps(points,wall_nodes,angle_nodes)
        centroid=p.astype(float).mean(1)
        goal=np.square(centroid).sum(-1)
        shape=np.square(p-centroid[:,None]).sum(-1).mean(-1)
        expected=24*goal+18*shape+50000*np.square(np.maximum(.008-gap,0)).sum((1,2))
        # A float32 cost consistency tolerance, not a safety-certificate tolerance.
        np.testing.assert_allclose(computed,expected,rtol=1e-5,atol=5e-4)
        results.append(dict(arm=arm,rows=count,maximum_cost_error=float(np.abs(computed-expected).max()),
            maximum_relative_error=float((np.abs(computed-expected)/np.maximum(1,np.abs(expected))).max())))
    write(HERE/'geometry_audit.json',dict(complete=True,frames=frames.tolist(),results=results,
        posthoc_cost_diagnostic_only=True,controls_unchanged=True,used_future_recorded_geometry_for_offline_test_only=True,
        original_theory=False,formal_safety_certificate=False))
    print(results,flush=True)


if __name__=='__main__':main()
