"""Single-team original-A calibration, no actor training or CMR branches."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import time
import numpy as np
import torch
import vmas

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
from research.mission_external_reference_v1 import run_job as external
from research.mppi_execution_reference_v1.adapter import MppiProposal
from research.mppi_open_calibration_v1.controller import Config,Controller
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.full_pair_physics_reference_v1.eligibility import installed as full_pairs
from research.canonical_contact_reference_v1.kernel import installed as canonical
from research.canonical_contact_reference_v1.walls import snapshot
from research.native_substep_contact_v1.physics import ContactRecorder
from research.mission_obstruction_audit_v1.geometry import padded_gaps
from scripts.run_task_preserving_benchmark import reference_pd_action
from tcfm_mappo.heterogeneous_execution import FAULT_CONDITIONS,HeterogeneousFaultCondition
from vmas.simulator.core import World

SCENE=10430901
FAULT=20430901
HORIZON=240


def jobs():
    arms=[dict(arm='pd',samples=128,temperature=1.)]
    arms += [dict(arm=f'mppi_l{temperature:g}_k{samples}',samples=samples,temperature=temperature)
             for temperature in (1.,.1,.01) for samples in (128,1024)]
    return [dict(condition=condition,**arm) for condition in ('healthy','dual_mixed') for arm in arms]


def setup(job):
    primary=read(ROOT/'results/c3mr_contact_mitigation_final_protocol_v1/protocol.json')
    actor=next(a for a in read(external.HERE/'manifest.json')['actors'] if a['label']=='actor_seed22')
    actor_protocol=read(ROOT/actor['run']/'protocol.json')
    config=dict(actor_protocol['task']);config.pop('max_steps',None);config.pop('reference_method',None)
    pilot=external.parent.base.run_pilot.pilot
    config.update(pilot.SAFETY)
    from scripts.run_c3mr_stress_calibration import PROFILES
    config.update(PROFILES[primary['stress_profile']],episode_mode='mission',geometry_split='train',
        task_sequence_split='passage',safety_filter_mode='cbf',tracking_gain=0.)
    condition=FAULT_CONDITIONS['dual_mixed'] if job['condition']=='dual_mixed' else HeterogeneousFaultCondition(
        'known_healthy_calibration',failed_gain=1.,failed_delay=0,failed_count=2)
    gains=read(ROOT/'results/stronger_controls_test_v1/protocol.json')['frozen_selection']['selected']['gains']
    recovery=replace(external.parent.base.run_pilot.RECOVERY,
        position_gain=float(gains[0]),slot_gain=float(gains[1]),damping=float(gains[2]))
    return primary,config,condition,recovery


def run_job(job,folder,max_steps=HORIZON):
    folder.mkdir(exist_ok=False)
    primary,config,condition,recovery=setup(job)
    cfg=Config(samples=job['samples'],temperature=job['temperature'])
    enabled=job['arm']!='pd'
    wrappers=[]

    class Scenario(external.parent.BufferedScenario):
        def make_world(self,*args,**kwargs):
            world=super().make_world(*args,**kwargs)
            proposal=MppiProposal(self,self.joint_adapter,False,world)
            if enabled:
                proposal.enabled=True
                proposal.controller=Controller(1,cfg,known_healthy=job['condition']=='healthy')
            self.heterogeneous_channel.apply=proposal
            wrappers.append(proposal)
            return world

    torch.set_num_threads(1);torch.manual_seed(SCENE);np.random.seed(SCENE)
    sc=Scenario('continuous','affine',fault_condition=condition,fault_seed=FAULT,
        fault_horizon=max_steps,lead_scale=primary['lead_scale'],delay_tube_scale=0.)
    rows=[];wall_rows=[];positions=[]
    started=time.perf_counter()
    with full_pairs(),canonical(),patch.object(external.parent.base.execution,'project_joint_queue_command',external.project_with_restoration):
        env=vmas.make_env(sc,num_envs=1,device='cpu',seed=SCENE,continuous_actions=True,max_steps=max_steps,**config)
        sc.configure_real_ablation('full')
        env.reset();sc.episode_terminal_stage.fill_(0)
        assert int(sc.stage[0])==0 and sc.world.batch_dim==1 and len(sc.world.agents)==5
        initial=torch.stack([a.state.pos for a in sc.world.agents],1).numpy().copy()
        positions.append(initial)
        original_step=World.step
        def stepped(world):
            if world is sc.world:wall_rows.append(snapshot(sc))
            return original_step(world)
        with ContactRecorder(sc.world,max_steps) as monitor,patch.object(World,'step',stepped),torch.no_grad():
            completed=False
            for t in range(max_steps):
                monitor.frame=t;monitor.substep=-1
                action=reference_pd_action(sc,recovery)
                env.step(list(action.unbind(1)))
                assert monitor.substep==2
                p=torch.stack([a.state.pos for a in sc.world.agents],1).numpy().copy()
                positions.append(p)
                rows.append(dict(distance=float(sc.center_distance[0]),reference_error=float(sc.current_formation_error[0]),
                    exact_error=float(sc.exact_task_error[0]),stage=int(sc.stage[0]),completed=bool(sc.episode_completed[0])))
                if rows[-1]['completed']:
                    completed=True;break
        assert len(wrappers)==1 and wrappers[0].calls==len(rows)
        frames=len(rows)
        p=np.stack(positions,1)
        centers=np.stack([r[0] for r in wall_rows],1);angles=np.stack([r[1] for r in wall_rows],1)
        nodes=np.concatenate((monitor.positions[:,:frames],p[:,1:,None]),axis=2)
        literal,padded=padded_gaps(nodes,centers[:,:,None],angles[:,:,None])
        contact=(padded<0).any((-1,-2))
        wrapper=wrappers[0]
        commands={key:np.stack([r[key] for r in wrapper.records]) for key in wrapper.records[0]}
        np.savez_compressed(folder/'commands.npz',**commands)
        np.savez_compressed(folder/'trajectory.npz',positions=p,wall_centers=centers,wall_angles=angles,
            substep_positions=monitor.positions[:,:frames],force_magnitude=monitor.magnitudes[:,:frames],
            distance=np.array([r['distance'] for r in rows]),reference_error=np.array([r['reference_error'] for r in rows]),
            exact_error=np.array([r['exact_error'] for r in rows]),completed=np.array([r['completed'] for r in rows]))
        # Exogenous truth is saved only after control has stopped, never passed to controllers.
        ch=sc.heterogeneous_channel
        np.savez_compressed(folder/'exogenous.npz',initial_positions=initial,waypoints=sc.waypoint_positions.numpy(),
            gains=ch.base_gains.numpy(),delays=ch.base_delays.numpy(),held=ch.hold_table.numpy(),noise=ch.force_noise.numpy())
        diag=wrapper.controller.diagnostics if enabled else []
        write(folder/'sampling.json',dict(rows=diag,upstream_core_unchanged=True,passive=True))
        delta=np.diff(np.concatenate((np.zeros_like(commands['final'][:1]),commands['final']),axis=0),axis=0)
        result=dict(job=job,complete=True,completed_A=completed,frames=frames,capped_frames=frames if completed else max_steps,
            padded_geometry_contact_frames=int(contact.sum()),literal_overlap_frames=int((literal<0).any((-1,-2)).sum()),
            force_active_frames=int((monitor.magnitudes[:,:frames]>1e-6).any((2,3)).sum()),
            initial_A_distance=float(np.linalg.norm(initial.mean(1)-sc.waypoint_positions[:,0].numpy(),axis=-1)[0]),
            final_distance=rows[-1]['distance'],final_reference_error=rows[-1]['reference_error'],
            waypoint_radius=float(sc.waypoint_radius),formation_tolerance=float(sc.formation_tolerance),
            command_change_square_sum=float(np.square(delta.astype(float)).sum()),
            mean_command_norm={key:float(np.linalg.norm(commands[key],axis=-1).mean()) for key in ('nominal','proposed','final')},
            mean_sample_ESS=float(np.mean([r['ess'] for r in diag])) if diag else None,
            minimum_sample_ESS=float(min(r['minimum_ess'] for r in diag)) if diag else None,
            mean_maximum_weight=float(np.mean([r['maximum_weight'] for r in diag])) if diag else None,
            maximum_update_reconstruction_error=float(max(r['update_reconstruction_error'] for r in diag)) if diag else None,
            elapsed_seconds=time.perf_counter()-started,CMR=False,nominal='frozen_selected_PD_not_actor',
            known_healthy_model_prior=job['condition']=='healthy',scope='single-team_A-calibration_not_full-mission',
            original_theory=False,goal_achieved=False)
        write(folder/'results.json',result)
        if hasattr(env,'close'):env.close()
    return result
