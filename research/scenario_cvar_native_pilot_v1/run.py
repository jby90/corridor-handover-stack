import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from time import perf_counter
import numpy as np
import torch
from research.stopped_event_checkpoint_v1.seal import read, write, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def verify():
    for relative, expected in read(HERE/'input_lock.json')['files'].items():
        assert digest(ROOT/relative) == expected, relative


def main():
    from research.paired_margin_future_check_v1 import common as parent_common, run as parent_run
    from research.native_admission_reference_v1 import controller as native
    from research.public_model_validation_native_v1 import controller as public
    from research.scenario_cvar_filter_v1 import solver
    from research.scenario_cvar_numerical_runtime_v1.solver import local_qp
    from research.scenario_cvar_native_pilot_v1.binding import BatchProjection
    from tcfm_mappo import joint_queue_execution as execution
    verify()
    torch.set_num_threads(1)
    started = perf_counter()
    projector = solver.Projector()
    original_call = native.AuditedDelegate.__call__
    original_verify, original_here = parent_common.verify, parent_common.HERE
    context_names = ('positions', 'velocities', 'queue', 'cache', 'gains', 'delays',
                     'wall_centers', 'wall_angles', 'hold_probability', 'sigma')
    hook_rows = []

    def check():
        with patch.object(parent_common, 'HERE', original_here):
            original_verify()
        verify()

    def delegated(self, intended):
        assert len(public.CREATED) == 1
        owner = public.CREATED[0]
        assert self is owner.delegate and self.signal is owner.signal
        frame = owner.calls
        if frame < 49:
            return original_call(self, intended)
        context = {key: owner.controller.model.context[key].detach().cpu().numpy().copy() for key in context_names}
        assert len(owner.controller.validation_rows) == frame+1
        plan = owner.controller.validation_rows[-1]['final_plan'].copy()
        plan[:, 0] = intended.detach().cpu().numpy()
        safe, row = projector.project(context, plan, frame)
        binding = BatchProjection(context, safe, row)
        with patch.object(execution, 'project_joint_queue_command', binding):
            answer = original_call(self, intended)
        assert binding.calls == 6
        np.testing.assert_array_equal(intended.detach().cpu().numpy(), safe[:, 0])
        m = owner.controller.config.replicas
        with torch.no_grad():
            owner.controller.optimizer.U = torch.as_tensor(safe, device=owner.controller.device).reshape(
                6, 12, 10).repeat_interleave(m, 0).clone()
        hook_rows.append(dict(frame=frame, root_projection_calls=binding.calls,
            issued_first_command_exact=True, projected_tail_retained_as_warm_start=True))
        write(HERE/'progress.json', dict(frame=frame, calls=len(hook_rows),
            empirical_feasible=row['sampled_feasible'], seconds=perf_counter()-started))
        if (frame+1) % 50 == 0:
            print(dict(frame=frame, CVaR_calls=len(hook_rows), feasible=row['sampled_feasible'],
                seconds=perf_counter()-started), flush=True)
        return answer

    try:
        with patch.object(parent_common, 'HERE', HERE/'native'), patch.object(parent_common, 'verify', check), \
             patch.object(native.AuditedDelegate, '__call__', delegated), patch.object(solver, 'local_qp', local_qp):
            parent_run.main(Namespace(sample=15, mm=8, gpu=0))
        assert [r['frame'] for r in projector.rows] == list(range(49, 600))
        assert len(hook_rows) == 551
        write(HERE/'integration_status.json', dict(complete=True, root_calls=600,
            scenario_CVaR_calls=551, private_channel_reads_by_new_filter=0,
            no_projection_after_verified_command=True, tail_warm_start_changed_explicitly=True,
            elapsed_seconds=perf_counter()-started, original_theory=False,
            independent_superiority=False, goal_achieved=False))
        verify()
    finally:
        write(HERE/'filter_rows.json', projector.rows)
        write(HERE/'hook_rows.json', hook_rows)
        if projector.plans:
            np.savez_compressed(HERE/'projected_plans.npz', plans=np.stack(projector.plans))


if __name__ == '__main__':
    main()
