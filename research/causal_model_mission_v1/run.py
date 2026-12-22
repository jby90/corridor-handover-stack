"""Complete original mission, with the frozen causal context proxy only."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'third_party/VMAS')]
from research.projection_cost_contract_v1.common import history as old_history, source_gate, read, write, digest
from research.mppi_execution_reference_v1.adapter import MppiProposal
from research.gradient_mpc_reference_v1.controller import Controller
from research.mppi_transfer_reference_v1.common import selected_config
from research.causal_model_adapter_v1.adapter import ControllerProxy, EPISODES


def history():
    old_history()
    prior = ROOT/'research/causal_model_adapter_v1'
    for key, expected in read(prior/'inventory.json')['hashes'].items():
        assert digest(ROOT/key) == expected, key


def save(path, rows):
    if rows:
        np.savez_compressed(path, **{key: np.stack([r[key] for r in rows]) for key in rows[0]})


def main():
    history(); source_gate()
    folder = HERE/'runs/repair6'
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copy2(HERE/'PROTOCOL.md', folder/'PROTOCOL.md')
    from research.mppi_transfer_reference_v1 import job as frozen
    from research.mppi_transfer_reference_v1 import adapter as factory

    class CompleteProposal(MppiProposal):
        def __init__(self, scenario, delegate, enabled, world):
            super().__init__(scenario, delegate, False, world)
            assert enabled and self.E == 48
            self.enabled = True
            self.controller = ControllerProxy(self, Controller(self.E, selected_config(), known_healthy=False), EPISODES)
            factory.CREATED.append(self)

    saved = frozen.HERE, frozen.source_gate, frozen.history, factory.CalibratedProposal, sys.argv
    frozen.HERE, frozen.source_gate, frozen.history = folder, source_gate, history
    factory.CalibratedProposal = CompleteProposal
    sys.argv = [str(__file__), 'mppi']
    path = ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    status = read(path)
    status.update(required_exec_sessions_running=True,
                  active_execution=dict(state='complete original batch48 mission, six causal repairs', required_sessions_running=True),
                  previous_goal_turn_classification='progress', this_goal_turn_classification='progress')
    write(path, status)
    result = dict(complete=False, original_theory=False, goal_achieved=False,
                  original_batch=48, horizon=600, enabled_episodes=EPISODES, failures=[])
    started = time.perf_counter()
    try:
        frozen.main()
        assert len(factory.CREATED) == 1
        wrapper = factory.CREATED[0]
        assert wrapper.calls == len(wrapper.controller.contexts) == 600
        result.update(complete=True, controller_calls=wrapper.calls, GPU=torch.cuda.get_device_name(0))
    except Exception:
        result['failures'].append(traceback.format_exc())
    finally:
        frozen.HERE, frozen.source_gate, frozen.history, factory.CalibratedProposal, sys.argv = saved
        if factory.CREATED:
            wrapper = factory.CREATED[0]
            save(folder/'forwarded_contexts.npz', wrapper.controller.contexts)
            save(folder/'observer.npz', wrapper.controller.engine.rows)
            save(folder/'refinement.npz', wrapper.controller.refinements)
            result['observed_controller_calls'] = wrapper.calls
        result['elapsed_seconds'] = time.perf_counter()-started
        write(folder/'result.json', result)
        status = read(path)
        status.update(required_exec_sessions_running=False,
                      active_execution=dict(state='complete mission job terminal; evaluation pending', required_sessions_running=False))
        write(path, status)
    history(); source_gate()
    print(result, flush=True)
    if not result['complete']:
        raise RuntimeError('Complete mission gate failed; inspect retained trace')


if __name__ == '__main__':
    main()
