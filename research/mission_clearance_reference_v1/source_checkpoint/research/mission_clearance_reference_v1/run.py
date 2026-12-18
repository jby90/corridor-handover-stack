"""Whole original task, same kernel/faults/actor, one ordinary clearance parameter."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from dataclasses import replace,asdict
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,load,digest
from research.canonical_contact_reference_v1 import run as canonical
from research.canonical_contact_reference_v1.kernel import installed as promoted_kernel
from research.canonical_contact_reference_v1.walls import snapshot as wall_snapshot
from research.full_pair_physics_reference_v1.eligibility import installed as full_pairs
from research.native_capture_interface_v1.hook import RootHook
from research.mission_clearance_reference_v1.configuration import buffered_config
from research.mission_obstruction_audit_v1.finalize import verify,verify_old
from vmas.simulator.core import World

base=canonical.base


class BufferedScenario(base.FullScenario):
    def make_world(self,*args,**kwargs):
        world=super().make_world(*args,**kwargs)
        self.joint_adapter.config=buffered_config(self.joint_adapter.config)
        return world


def main():
    assert read(HERE/'preflight/results.json')['passed']
    verify_old();verify()
    latest=ROOT/'research/mission_obstruction_audit_v1'
    assert read(latest/'stage_audit.json')['complete']
    for key,expected in read(latest/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected,key
    out=HERE/'native_run'
    out.mkdir(exist_ok=False)
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[
        ROOT/'research/native_capture_interface_v1/hook.py',ROOT/'research/canonical_contact_reference_v1/run.py',
        ROOT/'research/canonical_contact_reference_v1/kernel.py',ROOT/'research/full_pair_physics_reference_v1/eligibility.py',
        ROOT/'research/native_substep_contact_v1/physics.py',ROOT/'src/tcfm_mappo/joint_queue_projection.py',
        ROOT/'src/tcfm_mappo/joint_queue_execution.py',ROOT/'third_party/VMAS/vmas/simulator/core.py']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    write(out/'source_lock.json',hashes)
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    primary=read(ROOT/'results/c3mr_contact_mitigation_final_protocol_v1/protocol.json')
    base.run_pilot.verify_protocol(primary)
    gains=read(ROOT/'results/stronger_controls_test_v1/protocol.json')['frozen_selection']['selected']['gains']
    recovery=replace(base.run_pilot.RECOVERY,position_gain=float(gains[0]),slot_gain=float(gains[1]),damping=float(gains[2]))
    saved=(base.run_pilot.DelayTubeSafetyScenario,base.execution.project_joint_queue_command,
        base.run_pilot.pilot.vmas.make_env,base.run_pilot.instance.branch_rollout_by_code,
        base.run_pilot.commitment.fork_env,World.step)
    captured,monitor_slot=[],[None]
    centers=np.empty((48,600,4,2),np.float32)
    angles=np.empty((48,600,4),np.float32)
    velocities=np.empty((48,600,5,2),np.float32)
    started=time.perf_counter()

    def observe(frame):
        sc=captured[0].scenario
        return dict(position=torch.stack([a.state.pos for a in sc.world.agents],1).detach().cpu().numpy().copy(),
            velocity=torch.stack([a.state.vel for a in sc.world.agents],1).detach().cpu().numpy().copy(),
            complete=sc.episode_completed.detach().cpu().numpy().copy(),stage=sc.stage.detach().cpu().numpy().copy())

    with full_pairs(),promoted_kernel(),RootHook(observer=observe) as hook:
        def maker(*args,**kwargs):
            env=saved[2](*args,**kwargs)
            if isinstance(env.scenario,BufferedScenario):
                captured.append(env)
                assert len(captured)==1
                hook.register(env.scenario.heterogeneous_channel)
                monitor=base.ContactRecorder(env.scenario.world,600)
                monitor.frame=-1
                monitor.__enter__();monitor_slot[0]=monitor
            return env

        def step(world):
            monitor=monitor_slot[0]
            if monitor is None or world is not monitor.world:
                return saved[5](world)
            monitor.frame+=1;monitor.substep=-1
            centers[:,monitor.frame],angles[:,monitor.frame]=wall_snapshot(captured[0].scenario)
            result=saved[5](world)
            velocities[:,monitor.frame]=torch.stack([a.state.vel for a in world.agents],1).detach().cpu().numpy()
            if (monitor.frame+1)%100==0:
                print(dict(root_frames=monitor.frame+1,elapsed_seconds=time.perf_counter()-started),flush=True)
            return result

        def eligible(policy,env,codes,mask,*args,**kwargs):
            env.scenario.joint_adapter.episodes=mask.nonzero().flatten().tolist()
            return saved[3](policy,env,codes,mask,*args,**kwargs)

        base.run_pilot.DelayTubeSafetyScenario=BufferedScenario
        base.execution.project_joint_queue_command=base.project_substep_jump
        base.run_pilot.pilot.vmas.make_env=maker
        base.run_pilot.instance.branch_rollout_by_code=eligible
        base.run_pilot.commitment.fork_env=base.thin_diagnostic_fork
        World.step=step
        try:
            spec=dict(actor='actor_seed22',scene_seed=8421004,fault_seed=9421004,episodes=48,horizon=600,
                gate={'horizon':8},planner={'maximum_rounds':6,'soft_wall_seconds':20.})
            folder=out/'strongest_arm'
            summary=base.run_pilot.run('frozen_dasr',spec,primary,recovery,folder)
            sc=captured[0].scenario;monitor=monitor_slot[0]
            assert len(hook.rows)==600 and monitor.frame==599 and monitor.substep==2
            base.save_substeps(folder,monitor)
            np.savez_compressed(folder/'actual_walls.npz',centers=centers,angles=angles)
            np.savez_compressed(out/'hook_commands.npz',**hook.arrays())
            np.savez_compressed(out/'native_velocity.npz',after=velocities)
            write(folder/'joint_projection.json',sc.joint_adapter.trace)
            joint={key:np.stack([v[key] for v in sc.joint_adapter.command_rows],1) for key in ('before','after')}
            np.savez_compressed(folder/'joint_command_trace.npz',**joint)
            execution=load(folder/'execution.npz')
            np.testing.assert_array_equal(joint['after'],execution['intended'])
            np.testing.assert_array_equal(hook.arrays()['before'],hook.arrays()['after'])
            np.testing.assert_array_equal(hook.arrays()['after'],execution['intended'])
            assert len(sc.joint_adapter.trace)==28800
            assert hashes=={str(p.relative_to(ROOT)):digest(p) for p in paths}
            result=dict(complete=True,summary=summary,configuration=asdict(sc.joint_adapter.config),root_calls=600,
                foreign_channel_calls=hook.foreign_calls,GPU_actor=True,GPU_name=torch.cuda.get_device_name(),
                elapsed_seconds=time.perf_counter()-started,episodes=48,development_reference=True,
                simulator='VMAS native; NOT Gazebo',non_real_time=True,original_theory=False,objective_achieved=False)
            write(out/'results.json',result)
            print({k:v for k,v in result.items() if k!='summary'},flush=True)
        except Exception:
            write(out/'failure.json',dict(complete=False,root_calls=len(hook.rows),traceback=traceback.format_exc()))
            raise
        finally:
            if monitor_slot[0] is not None:
                monitor_slot[0].__exit__();monitor_slot[0]=None
            (base.run_pilot.DelayTubeSafetyScenario,base.execution.project_joint_queue_command,
                base.run_pilot.pilot.vmas.make_env,base.run_pilot.instance.branch_rollout_by_code,
                base.run_pilot.commitment.fork_env,World.step)=saved


if __name__=='__main__':
    main()
