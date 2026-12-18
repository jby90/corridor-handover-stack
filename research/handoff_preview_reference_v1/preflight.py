import os
from types import SimpleNamespace
import numpy as np
import torch
from research.handoff_preview_reference_v1.common import HERE, ROOT, hashes, assert_lock, write
from research.handoff_preview_reference_v1.bridge import Bridge
from research.capture_full_mission_reference_v1.controller import Controller
from research.shared_public_model_reference_v1.controller import Controller as Original
from research.mppi_transfer_reference_v1.common import selected_config
from research.mppi_solver_diagnostic_v1.model import KEYS


if __name__ == '__main__':
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    path = HERE / f'preflight_gpu{gpu}.json'
    assert not path.exists()
    assert_lock()
    with np.load(ROOT / 'research/projection_cost_contract_v1/model_payloads.npz') as z:
        contexts = [{k: z[k][t].copy() for k in KEYS} for t in (0, 1)]
    owner = SimpleNamespace(calls=0, bridge=Bridge(48))
    owner.public_task = lambda: dict(stage=np.zeros(48, int), previous_stage=np.zeros(48, int),
        distance=np.ones(48), command=np.tile([1., 0., 0.], (48, 1)), direction=np.tile([1., 0.], (48, 1)),
        next_target=np.tile([1., 0.], (48, 1)))
    original = Original(48, selected_config(), known_healthy=False)
    overlay = Controller(48, selected_config(), known_healthy=False, owner=owner)
    for t, c in enumerate(contexts):
        owner.calls = t
        a, _ = original.command(c)
        b, _ = overlay.command(c)
        owner.bridge.commit(b)
        np.testing.assert_array_equal(a, b)
        assert torch.equal(original.rng, overlay.rng)
        for key in original.refinements[-1]:
            np.testing.assert_array_equal(original.refinements[-1][key], overlay.refinements[-1][key])
        for key in original.signal.records[-1]:
            np.testing.assert_array_equal(original.signal.records[-1][key], overlay.signal.records[-1][key])
    assert not owner.bridge.events and overlay.model_inputs_verified == 2
    from research.handoff_preview_reference_v1.test_reference import inputs, warm
    c, task = inputs()
    active = Bridge(1)
    warm(active, c, task)
    u = active.modify(np.zeros((1, 5, 2)), c, frame=1, **task)
    assert active.events[-1]['accepted'] and np.isfinite(u).all() and np.abs(u).max() <= 1
    final = u.copy(); final[0, 0] *= .8
    active.commit(final)
    np.testing.assert_array_equal(active.active[0].queue[:, -1], final[0])
    assert_lock()
    write(path, dict(passed=True, physical_gpu=gpu, GPU=torch.cuda.get_device_name(0), files=hashes(),
        two_archived_contexts_shared_reference_actions_refinements_rng_and_signals_exact=True,
        inactive_public_observer_identity=True, actual_CPU_capture_bounded=True,
        actual_QP_queue_commit_exact=True, no_full_disabled600frame_sham_claim=True,
        new_native_worlds=0, original_theory=False))
    print(dict(passed=True, physical_gpu=gpu), flush=True)
