"""Two fixed development ablations; no new algorithm or physical future draw."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def nominal_view(context):
    import numpy as np
    result = dict(context)
    result['hold_probability'] = np.zeros_like(context['hold_probability'])
    result['sigma'] = np.zeros_like(context['sigma'])
    return result


def verify():
    from research.stopped_event_checkpoint_v1.seal import read, digest
    for name, expected in read(HERE/'input_lock.json')['files'].items():
        assert digest(ROOT/name) == expected, name


def main(args):
    import numpy as np
    from argparse import Namespace
    from research.stopped_event_checkpoint_v1.seal import write
    from research.scenario_cvar_native_pilot_v1 import run as native_run
    from research.scenario_cvar_native_pilot_v1 import analyse as analyse
    from research.scenario_cvar_filter_v1.risk import Evaluator
    from research.public_model_validation_native_v1 import controller as public
    from research.paired_margin_future_check_v1 import run as parent_run
    verify()
    output = HERE/args.mode
    output.mkdir(exist_ok=False)
    original_here, original_verify = native_run.HERE, native_run.verify
    original_command, original_call = public.Controller.command, public.Proposal.__call__
    original_bind, original_parent = Evaluator.bind, parent_run.main
    saved = {}
    restored = []

    def check():
        with patch.object(native_run, 'HERE', original_here):
            original_verify()
        verify()

    def command(self, context):
        answer = original_command(self, context)
        if args.mode == 'no_warm_tail':
            saved['plan'] = self.optimizer.U.detach().clone()
            saved['frame'] = self.owner.calls
        return answer

    def call(self, intended):
        frame = self.calls
        answer = original_call(self, intended)
        if args.mode == 'no_warm_tail' and frame >= 49:
            assert saved['frame'] == frame
            self.controller.optimizer.U = saved['plan']
            restored.append(dict(frame=frame, original_MPC_plan_restored=True))
        return answer

    def bind(self, context, horizon):
        return original_bind(self, nominal_view(context) if args.mode == 'nominal_kernel' else context, horizon)

    def parent(unused):
        return original_parent(Namespace(sample=15, mm=8, gpu=args.gpu))

    with patch.object(native_run, 'HERE', output), patch.object(native_run, 'verify', check), \
         patch.object(public.Controller, 'command', command), patch.object(public.Proposal, '__call__', call), \
         patch.object(Evaluator, 'bind', bind), patch.object(parent_run, 'main', parent):
        native_run.main()
    assert len(restored) == (551 if args.mode == 'no_warm_tail' else 0)
    write(output/'ablation_scope.json', dict(complete=True, mode=args.mode,
        physical_gpu=args.gpu, physical_sample=15, root=49,
        original_MPC_stochastic_kernel_unchanged=True,
        final_filter_stochastic=args.mode != 'nominal_kernel',
        projected_tail_used_for_next_MPC_initialization=args.mode != 'no_warm_tail',
        restores=restored, legacy_tail_retained_labels_overridden=args.mode == 'no_warm_tail',
        nominal64duplicates_are_not64independent_stochastic_samples=args.mode == 'nominal_kernel',
        original_theory=False, independent_superiority=False))
    with patch.object(analyse, 'HERE', output), patch.object(analyse, 'verify', check):
        analyse.main()
    verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('no_warm_tail', 'nominal_kernel'), required=True)
    parser.add_argument('--gpu', type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    setter = type(os.environ).__setitem__
    def enforce_gpu(environ, key, value):
        return setter(environ, key, str(args.gpu) if key == 'CUDA_VISIBLE_DEVICES' else value)
    with patch.object(type(os.environ), '__setitem__', enforce_gpu):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        main(args)
