"""One original-source run, with no cloned-loop replacement."""
import argparse
import os
from unittest.mock import patch


def main(args):
    from argparse import Namespace
    from dataclasses import asdict
    from research.current_policy_pair_pilot_v1 import common as frozen, worker, streams
    from research.public_model_validation_native_v1 import controller as public
    from research.paired_margin_future_check_v1.common import HERE, adjusted, verify, write
    verify()
    output = HERE/'runs'/f's{args.sample}_m{args.mm}'
    original_refresh = streams.refresh
    original_verify = frozen.verify
    interventions = []

    def refresh(channel, root, sample):
        law = original_refresh(channel, root, sample)
        assert root == 49 and sample == args.sample and len(public.CREATED) == 1
        owner = public.CREATED[0]
        assert channel is owner.scenario.heterogeneous_channel
        delegate = owner.delegate
        chain = []
        while 'config' not in delegate.__dict__:
            chain.append(type(delegate).__module__+'.'+type(delegate).__name__)
            delegate = delegate.__dict__['delegate']
        old = delegate.config
        delegate.config = adjusted(old, args.mm)
        expected = asdict(old)
        expected['clearance'] = args.mm/1000
        assert asdict(delegate.config) == expected
        interventions.append(dict(root=root, sample=sample, law=law, chain=chain,
            before=asdict(old), after=asdict(delegate.config)))
        return law

    def check():
        original_verify()
        verify()

    with patch.object(frozen, 'job', lambda *a, **k: output), \
         patch.object(frozen, 'verify', check), patch.object(streams, 'refresh', refresh):
        worker.main(Namespace(root=49, part=0, mode='direct', sample=args.sample,
                              dose=8, gpu=args.gpu))
    assert len(interventions) == 1
    verify()
    write(output/'binding.json', dict(complete=True, interventions=interventions,
        fixed_root_only=True, hypothetical_copy_configuration_may_change=True,
        original_theory=False, independent_superiority=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=int, choices=range(8, 16), required=True)
    parser.add_argument('--mm', type=int, choices=(8, 18), required=True)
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
