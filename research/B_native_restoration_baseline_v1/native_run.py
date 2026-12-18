import os
import sys
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import runpy
from time import perf_counter
PROCESS_STARTED = perf_counter()
from unittest.mock import patch
import numpy as np
import torch
from research.B_native_restoration_baseline_v1.common import HERE, MODES, native, verify, hashes, gate, read, write, tests
from research.B_native_restoration_baseline_v1.projection import Projector
from research.B_native_restoration_baseline_v1.scope import scoped_projector
from research.parameter_information_routing_v1 import common as source_common
from research.public_model_validation_native_v1 import controller as public
from tcfm_mappo import scenario as scenario_module
from tcfm_mappo.scenario import Scenario


def main(mode):
    entry_started = perf_counter()
    assert mode in MODES
    verify()
    if mode == 'restoration':
        gate()
    original = Scenario.pre_step
    projector = Projector() if mode == 'restoration' else None
    rows, foreign = [], [0]

    def scoped(scenario):
        root = public.CREATED[0].scenario if public.CREATED else None
        if scenario is not root:
            foreign[0] += 1
            return original(scenario)
        started = perf_counter()
        frames = scenario.step_count.detach().cpu().numpy().copy()
        assert (frames == frames[0]).all()
        before = torch.stack([a.state.force.clone() for a in scenario.world.agents], 1)
        old_alias = scenario_module.project_cbf_forces
        if projector is not None:
            projector.frame = int(frames[0])
        with scoped_projector(scenario_module, scenario, root, projector) as replaced:
            result = original(scenario)
        assert scenario_module.project_cbf_forces is old_alias and scenario.safety_filter_mode == 'cbf'
        after = torch.stack([a.state.force.clone() for a in scenario.world.agents], 1)
        rows.append(dict(frame=frames, replaced=np.full(6, replaced), alias_restored=np.ones(6, bool),
            before=before.detach().cpu().numpy().copy(), after=after.detach().cpu().numpy().copy(),
            root_filter_seconds=np.full(6, perf_counter()-started)))
        return result

    argv = sys.argv
    started = perf_counter()
    try:
        sys.argv = [argv[0], 'neither']
        with patch.object(source_common, 'HERE', HERE / mode), patch.object(source_common, 'verify', verify), \
             patch.object(source_common, 'hashes', hashes), patch.object(Scenario, 'pre_step', scoped):
            runpy.run_module('research.parameter_information_routing_v1.run', run_name='__main__')
        assert len(rows) == 600 and len(public.CREATED) == 1
        assert read(native(mode) / 'result.json')['private_parameter_reads'] == 0
        assert projector is None or len(projector.rows) == 600
        write(HERE / mode / 'scope_result.json', dict(complete=True, root_filter_calls=600,
            replaced_calls=600 if projector else 0, foreign_calls=foreign[0],
            private_information_reads=0, core_work=public.CREATED[0].controller.engine.audit(),
            elapsed_including_wrapper_setup_seconds=perf_counter()-started,
            elapsed_from_before_heavy_imports_seconds=perf_counter()-PROCESS_STARTED,
            elapsed_from_main_entry_seconds=perf_counter()-entry_started,
            root_scope_only=True, hypothetical_CMR_filter_unchanged=True,
            all_other_control_and_physics_unchanged=True, original_theory=False,
            matched_total_work_superiority_established=False))
    finally:
        sys.argv = argv
        if rows:
            np.savez_compressed(HERE / mode / 'scope.npz', **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        if projector is not None:
            if projector.rows:
                np.savez_compressed(HERE / mode / 'projector.npz',
                    **{k: np.stack([r[k] for r in projector.rows]) for k in projector.rows[0]})
            write(HERE / mode / 'projector_failures.json', projector.failures)
        if not (HERE / mode / 'scope_result.json').exists():
            write(HERE / mode / 'scope_result.json', dict(complete=False, root_filter_calls=len(rows),
                foreign_calls=foreign[0], failed_or_partial_run_retained=True,
                elapsed_including_wrapper_setup_seconds=perf_counter()-started, original_theory=False))


if __name__ == '__main__':
    main(sys.argv[1])
