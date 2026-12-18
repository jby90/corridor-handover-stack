import os
import numpy as np
import torch
from research.shared_public_model_reference_v1.common import ROOT, HERE, read, write, hashes, assert_lock
from research.shared_public_model_reference_v1.controller import Controller
from research.shared_public_model_reference_v1.signals import PublicSignal
from research.gradient_mpc_reference_v1.controller import Controller as Raw
from research.mppi_transfer_reference_v1.common import selected_config
from research.mppi_solver_diagnostic_v1.model import KEYS


def main():
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    path = HERE/f'preflight_gpu{gpu}.json'
    assert not path.exists()
    assert_lock()
    with np.load(ROOT/'research/projection_cost_contract_v1/model_payloads.npz') as z:
        contexts = [{k: z[k][t].copy() for k in KEYS} for t in (0, 1)]
        archived = z['selected_plan'][:2, :, 0].copy()
    raw = Raw(48, selected_config(), known_healthy=False)
    sham = Controller(48, selected_config(), known_healthy=False, signal=PublicSignal(48, enabled=False))
    enabled = Controller(48, selected_config(), known_healthy=False)
    for t, c in enumerate(contexts):
        a, _ = raw.command(c)
        b, _ = sham.command(c)
        u, _ = enabled.command(c)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, archived[t])
        assert torch.equal(raw.rng, sham.rng) and torch.equal(raw.rng, enabled.rng)
        for key in raw.refinements[-1]:
            np.testing.assert_array_equal(raw.refinements[-1][key], sham.refinements[-1][key])
        assert u.shape == (48, 5, 2) and np.isfinite(u).all() and np.abs(u).max() <= 1
    assert raw.refinements and enabled.model_inputs_verified == sham.model_inputs_verified == 2
    assert_lock()
    report = dict(passed=True, physical_gpu=gpu, GPU=torch.cuda.get_device_name(0), files=hashes(),
        two_actual_archived_contexts=True, identity_actions_and_refinements_byte_exact=True,
        identity_matches_archived_raw_actions=True, sampling_rng_isolation=True,
        enabled_plans_finite_bounded=True, actual_MPC_signal_inputs_exact=True,
        new_native_worlds=0, original_theory=False)
    write(path, report)
    print({k: v for k, v in report.items() if k != 'files'}, flush=True)


if __name__ == '__main__':
    main()
