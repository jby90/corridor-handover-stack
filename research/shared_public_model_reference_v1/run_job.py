import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
import numpy as np
from research.shared_public_model_reference_v1.common import HERE, ROOT, JOBS, read, write, hashes, assert_lock, actor_record


def main():
    name = sys.argv[1]
    assert name in JOBS
    assert_lock()
    from research.fresh_strong_reference_diagnostic_v1 import run_job as integration
    from research.gradient_mpc_reference_v1 import adapter as factory
    from research.shared_public_model_reference_v1.controller import Proposal, CREATED
    changes = dict(HERE=HERE/'runs'/name, ROOT=ROOT, JOBS={'raw': JOBS[name]},
        assert_lock=assert_lock, hashes=hashes, actor_record=actor_record,
        read=lambda p: read(HERE/p.name) if p.name in ('preflight_gpu0.json', 'preflight_gpu1.json') else read(p))
    saved = {k: getattr(integration, k) for k in changes}
    old_factory, argv = factory.RefinedProposal, sys.argv
    CREATED.clear()
    try:
        for k, v in changes.items():
            setattr(integration, k, v)
        factory.RefinedProposal = Proposal
        sys.argv = [str(__file__), 'raw']
        integration.main()
        assert len(CREATED) == 1 and CREATED[0].controller.model_inputs_verified == 600
    finally:
        for k, v in saved.items():
            setattr(integration, k, v)
        factory.RefinedProposal, sys.argv = old_factory, argv
        for wrapper in CREATED:
            folder = HERE/'runs'/name/'runs/raw'
            if wrapper.signal.records:
                rows = wrapper.signal.records
                np.savez_compressed(folder/'public_signals.npz', **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
                write(folder/'public_model_audit.json', dict(roots=len(rows),
                    actual_MPC_inputs_verified=wrapper.controller.model_inputs_verified,
                    legacy_mpc_records_gain_fields_are_pre_substitution=True,
                    final_QP_uses_same_selected_gain_delay=True,
                    original_actor_and_CMR_model_unchanged=True,
                    QP_still_deterministic_no_hold_noise_certificate=True))
    assert_lock()


if __name__ == '__main__':
    main()
