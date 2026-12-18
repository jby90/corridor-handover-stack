import argparse
import os
from unittest.mock import patch


def main(args):
    import copy
    import shutil
    import traceback
    from time import perf_counter
    import numpy as np
    import torch
    from research.native_24scene_mechanism_ablation_v1.common import (
        HERE,
        ROOT,
        NEW_MODES,
        UPSTREAM_ROLLOUTS_PLAIN992,
        jobs,
        linked,
        verify,
        hashes,
        read,
        write,
        load,
    )
    from research.cvar_new_scene_check_v1.binding import BatchProjection
    from research.B_native_restoration_baseline_v1 import native_run as base
    from research.parameter_information_routing_v1 import common as source_common
    from research.public_model_validation_native_v1 import controller as public
    from research.native_admission_reference_v1 import controller as native
    from research.scenario_cvar_filter_v1 import solver
    from research.scenario_cvar_filter_v1.risk import Evaluator
    from research.scenario_cvar_numerical_runtime_v1.solver import local_qp
    from research.cvar_mechanism_ablation_v1.run import nominal_view
    from research.mission_external_reference_v1 import run_job as external
    from vmas.simulator.core import World

    verify()
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    assert args.mode in NEW_MODES, args.mode
    job = next(j for j in jobs() if j['index'] == args.index and j['mode'] == args.mode)
    assert not linked(job)
    assert job['gpu'] == args.gpu
    assert read(HERE / f'preflight_gpu{args.gpu}.json')['passed']

    output = HERE / 'runs' / job['name']
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source_reproduced').mkdir()
    bootstrap = ROOT / 'research/scenario_cvar_native_pilot_v1/native/runs/s15_m8/source_reproduced/tests.xml'
    shutil.copy2(bootstrap, output / 'source_reproduced/tests.xml')

    specification = dict(
        id='neither',
        actor='actor_seed22',
        scene_seed=job['scene_seed'],
        fault_seed=job['fault_seed'],
        episodes=6,
        horizon=600,
        DASR_enabled=False,
        prediction_horizon=12,
        physical_gpu=args.gpu,
    )
    routed_jobs = copy.deepcopy(source_common.JOBS)
    routed_jobs['neither'] = specification
    original_delegate, original_bind = native.AuditedDelegate.__call__, Evaluator.bind
    original_step, original_installed = World.step, external.installed
    projector = solver.Projector()
    specs, traces = [], []
    work = dict(
        attempt_calls=0,
        completed_calls=0,
        attempted_world_frames=0,
        completed_world_frames=0,
        step_seconds=0.0,
    )
    started = perf_counter()
    result = dict(
        complete=False,
        job=job,
        specification=specification,
        from_reset=True,
        original_theory=False,
        independent_superiority=False,
        GPU=torch.cuda.get_device_name(0),
        GPU_properties=str(torch.cuda.get_device_properties(0)),
        logical_gpu=0,
    )

    def bind(self, context, horizon):
        return original_bind(self, nominal_view(context) if args.mode == 'nominal' else context, horizon)

    def delegated(self, intended):
        assert len(public.CREATED) == 1
        owner = public.CREATED[0]
        assert self is owner.delegate
        t = owner.calls
        if args.mode == 'point_proj':
            u_before = owner.controller.optimizer.U.detach().clone()
            answer = original_delegate(self, intended)
            assert torch.equal(owner.controller.optimizer.U, u_before)
            if (t + 1) % 100 == 0:
                print(
                    dict(job=job['name'], frame=t + 1, mode='point_proj', elapsed_seconds=perf_counter() - started),
                    flush=True,
                )
            write(output / 'progress.json', dict(frame=t + 1, elapsed_seconds=perf_counter() - started))
            return answer

        names = (
            'positions',
            'velocities',
            'queue',
            'cache',
            'gains',
            'delays',
            'wall_centers',
            'wall_angles',
            'hold_probability',
            'sigma',
        )
        context = {k: owner.controller.model.context[k].detach().cpu().numpy().copy() for k in names}
        plan = owner.controller.validation_rows[-1]['final_plan'].copy()
        plan[:, 0] = intended.detach().cpu().numpy()
        updated, row = projector.project(context, plan, t)
        callback = BatchProjection(context, updated, row)
        from tcfm_mappo import joint_queue_execution as execution

        with patch.object(execution, 'project_joint_queue_command', callback):
            answer = original_delegate(self, intended)
        assert callback.calls == 6
        np.testing.assert_array_equal(intended.detach().cpu().numpy(), updated[:, 0])
        with torch.no_grad():
            owner.controller.optimizer.U = (
                torch.as_tensor(updated, device=owner.controller.device)
                .reshape(6, 12, 10)
                .repeat_interleave(4, 0)
                .clone()
            )
        if (t + 1) % 50 == 0:
            print(
                dict(
                    job=job['name'],
                    frame=t + 1,
                    sampled_feasible=row['sampled_feasible'],
                    elapsed_seconds=perf_counter() - started,
                ),
                flush=True,
            )
        write(output / 'progress.json', dict(frame=t + 1, elapsed_seconds=perf_counter() - started))
        return answer

    def charged(world):
        now = perf_counter()
        work['attempt_calls'] += 1
        work['attempted_world_frames'] += world.batch_dim
        try:
            answer = original_step(world)
            work['completed_calls'] += 1
            work['completed_world_frames'] += world.batch_dim
            if public.CREATED and world is public.CREATED[0].scenario.world:
                traces.append(
                    dict(
                        positions=torch.stack([a.state.pos for a in world.agents], 1).numpy().copy(),
                        velocities=torch.stack([a.state.vel for a in world.agents], 1).numpy().copy(),
                    )
                )
            return answer
        finally:
            work['step_seconds'] += perf_counter() - now

    from contextlib import contextmanager

    @contextmanager
    def installed(parent, where, projection, actual_job):
        assert actual_job == specification
        with original_installed(parent, where, projection, actual_job) as state:
            try:
                yield state
            finally:
                specs.extend(copy.deepcopy(state[1]))

    native_path = output / 'source_reproduced/runs/neither'
    try:
        with patch.object(base, 'HERE', output), patch.object(base, 'native', lambda *a: native_path), patch.object(
            base, 'verify', verify
        ), patch.object(base, 'hashes', hashes), patch.object(base, 'PROCESS_STARTED', started), patch.object(
            source_common, 'JOBS', routed_jobs
        ), patch.object(
            native.AuditedDelegate, '__call__', delegated
        ), patch.object(
            Evaluator, 'bind', bind
        ), patch.object(
            solver, 'local_qp', local_qp
        ), patch.object(
            World, 'step', charged
        ), patch.object(
            external, 'installed', installed
        ):
            base.main('source_reproduced')
        assert len(specs) == 1
        for k in ('actor', 'scene_seed', 'fault_seed', 'episodes', 'horizon'):
            assert specs[0][k] == specification[k]
        assert len(traces) == 600
        if args.mode == 'point_proj':
            assert len(projector.rows) == 0 and len(projector.plans) == 0
        else:
            assert len(projector.rows) == 600
            assert [r['frame'] for r in projector.rows] == list(range(600))
        assert read(native_path / 'result.json')['private_parameter_reads'] == 0
        val = load(native_path / 'validation.npz')
        assert val['evaluated'].shape == (600, 6) and not bool(val['evaluated'].any())
        eng = public.CREATED[0].controller.engine.audit()
        assert eng['forward_only_calls'] == 7800 and eng['gradient_calls'] == 4800
        result.update(
            complete=True,
            actual_specification=specs[0],
            engine=eng,
            upstream_rollouts_per_world_root=UPSTREAM_ROLLOUTS_PLAIN992,
            validation_rollouts_per_world_root=0,
            from_step_zero=True,
            all_issued_commands_verified=True,
            projection_after_safety_filter=False,
            tail_plan_writeback=(args.mode == 'nominal'),
        )
        verify()
    except BaseException as exc:
        result.update(error_type=type(exc).__name__, failure=traceback.format_exc(), actual_specifications=specs)
        raise
    finally:
        result.update(
            elapsed_seconds=perf_counter() - started,
            physical_work=work,
            root_frames_recorded=len(traces),
            filter_calls=len(projector.rows),
        )
        write(output / 'result.json', result)
        write(output / 'filter_rows.json', projector.rows)
        if projector.plans:
            np.savez_compressed(output / 'projected_plans.npz', plans=np.stack(projector.plans))
        if traces:
            np.savez_compressed(output / 'root_trace.npz', **{k: np.stack([r[k] for r in traces]) for k in traces[0]})
        print({k: v for k, v in result.items() if k not in ('failure', 'actual_specifications')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, choices=range(4), required=True)
    parser.add_argument('--mode', choices=('point_proj', 'nominal'), required=True)
    parser.add_argument('--gpu', type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    setter = type(os.environ).__setitem__

    def enforce(environ, key, value):
        return setter(environ, key, str(args.gpu) if key == 'CUDA_VISIBLE_DEVICES' else value)

    with patch.object(type(os.environ), '__setitem__', enforce):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        main(args)
