import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
from types import SimpleNamespace
import numpy as np
import torch

from research.native_admission_reference_v1.common import HERE, ROOT, ATTRIBUTION, hashes, assert_lock, write
from research.native_admission_reference_v1.signals import AdmissionSignal
from research.capture_full_mission_reference_v1.controller import Controller
from research.handoff_preview_reference_v1.bridge import Bridge
from research.shared_public_model_reference_v1.signals import PublicSignal
from research.mppi_solver_diagnostic_v1.model import KEYS
from research.mppi_transfer_reference_v1.common import selected_config
from research.stopped_event_checkpoint_v1.seal import tests


if __name__ == '__main__':
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    path = HERE / f'preflight_gpu{gpu}.json'
    assert not path.exists()
    assert_lock()
    tests(HERE / 'tests.xml', 2)
    with np.load(ROOT / 'research/projection_cost_contract_v1/model_payloads.npz') as z:
        contexts = [{k:z[k][t].copy() for k in KEYS} for t in (0, 1)]
    controllers = []
    for signal in (PublicSignal(48), AdmissionSignal(48, admission_enabled=False)):
        owner = SimpleNamespace(calls=0, bridge=Bridge(48))
        owner.public_task = lambda: dict(stage=np.zeros(48, int), previous_stage=np.zeros(48, int),
            distance=np.ones(48), command=np.tile([1., 0., 0.], (48, 1)), direction=np.tile([1., 0.], (48, 1)),
            next_target=np.tile([1., 0.], (48, 1)))
        controllers.append((Controller(48, selected_config(), known_healthy=False, owner=owner, signal=signal), owner))
    for t, context in enumerate(contexts):
        outputs = []
        for controller, owner in controllers:
            owner.calls = t
            action, _ = controller.command(context)
            owner.bridge.commit(action)
            outputs.append(action)
        a, b = [c for c, _ in controllers]
        np.testing.assert_array_equal(*outputs)
        assert torch.equal(a.rng, b.rng)
        for key in a.refinements[-1]:
            np.testing.assert_array_equal(a.refinements[-1][key], b.refinements[-1][key])
        for key in a.signal.records[-1]:
            np.testing.assert_array_equal(a.signal.records[-1][key], b.signal.records[-1][key])
    folder = ROOT / 'research/handoff_preview_reference_v1/runs/old/runs/raw'
    from research.held_prefix_counterfactual_v1.common import load
    records = load(folder / 'mpc_records.npz')
    hook = load(folder / 'native_run/hook_commands.npz')
    baseline = load(folder / 'public_signals.npz')
    frozen = load(ATTRIBUTION / 'analysis/admission_reference_outputs/Cpreview_forecast_inputs.npz')
    signal = AdmissionSignal(48, admission_enabled=True)
    for t in range(600):
        queue = np.stack([hook['after'][:, k] if k >= 0 else np.zeros((48,5,2), np.float32)
            for k in range(t-3, t)], 2)
        context = dict(positions=hook['position'][:,t], velocities=hook['velocity'][:,t], queue=queue,
            gains=records['gains'][t], delays=records['delays'][t], nominal=records['nominal'][t],
            cache=(records['cache_lower'][t]+records['cache_upper'][t])/2,
            hold_probability=np.where(records['known_healthy'][t], 0., .15),
            sigma=np.where(records['known_healthy'][t], 0., .04), target=np.zeros((48,2)),
            slots=np.zeros((48,5,2)), wall_centers=np.zeros((48,13,4,2)), wall_angles=np.zeros((48,13,4)))
        output = signal.transform(context)
        for key in ('gains', 'delays', 'cache', 'sigma', 'hold_probability'):
            np.testing.assert_array_equal(output[key], frozen[key][t])
        np.testing.assert_array_equal(signal.admission_records[-1]['changed'], frozen['changed'][t])
        for key, value in signal.records[-1].items():
            if key not in ('gains', 'delays'):
                np.testing.assert_array_equal(value, baseline[key][t])
    assert_lock()
    write(path, dict(passed=True, physical_gpu=gpu, GPU=torch.cuda.get_device_name(0), files=hashes(),
        two_archived_context_actions_refinements_rng_signals_exact=True,
        all600_native_selector_matches_frozen_forecast=True, tests=2,
        no_full_disabled_native600_replay_claim=True, original_theory=False))
    print(dict(preflight_passed=True, physical_gpu=gpu), flush=True)
