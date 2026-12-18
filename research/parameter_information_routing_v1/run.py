import os
import sys
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = {'neither': '0', 'both': '1', 'upstream': '0', 'predictor': '1'}[sys.argv[1]]
import traceback
from time import perf_counter
from unittest.mock import patch

import numpy as np

from research.parameter_information_routing_v1.common import HERE, JOBS, FACTORS, hashes, verify, verify_gate, save_rows, write
from research.parameter_information_routing_v1.routing import Authority, tube_availability
from research.public_model_validation_native_v1 import controller
from research.native_admission_reference_v1 import controller as native_factory
from research.native_admission_reference_v1.integration import native_runner
from research.mission_external_reference_v1 import run_job as external
from research.mppi_execution_reference_v1.finite_horizon import cap_branch
from research.stopped_event_checkpoint_v1.seal import tests


if __name__ == '__main__':
    name = sys.argv[1]
    verify()
    tests(HERE/'tests.xml', 10)
    if name in ('upstream', 'predictor'):
        verify_gate()
    output = HERE/'runs'/name
    output.mkdir(parents=True, exist_ok=False)
    (output/'preflight').mkdir()
    write(output/'preflight/results.json', dict(passed=True, original_GPU_gates_and_routing_unit_tests=True))
    write(output/'job.json', dict(job=JOBS[name], factors=FACTORS[name], files=hashes(),
        privileged=name != 'neither', NOT_fair_method_comparison=True, original_theory=False))
    controller.MODE = 'plain992'
    assert not controller.CREATED
    parent = external.parent
    original = parent.BufferedScenario
    original_reader, original_width = original._compensation_parameters, original._apply_dynamic_width
    original_transform = native_factory.AdmissionSignal.transform
    instance = parent.base.run_pilot.instance
    old_branch = instance.branch_rollout_by_code
    branches = []
    authority = Authority(name)

    class RoutedProposal(controller.Proposal):
        def __call__(self, intended):
            with authority.outer(self.scenario):
                return super().__call__(intended)

    class RoutedScenario(original):
        def make_world(self, *args, **kwargs):
            world = super().make_world(*args, **kwargs)
            wrapper = RoutedProposal(self, self.joint_adapter, True, world)
            self.heterogeneous_channel.apply = wrapper
            authority.register(self, wrapper.signal)
            return world

        def pre_step(self):
            with authority.control(self):
                return super().pre_step()

        def _compensation_parameters(self):
            return authority.reader(self, original_reader(self))

        def _apply_dynamic_width(self, width):
            actual = self is authority.root and authority.phase == 'upstream'
            before = self.capacity_identified.detach().cpu().numpy().copy() if actual else None
            with tube_availability(authority, self):
                result = original_width(self, width)
            if actual:
                e = len(before)
                authority.tube_rows.append(dict(frame=np.full(e, authority.frame()),
                    informed=np.full(e, authority.U), identification_before=before,
                    availability_used=np.ones_like(before) if authority.U else before.copy(),
                    identification_restored=self.capacity_identified.detach().cpu().numpy().copy()))
            return result

    def transform(signal, context):
        return authority.transform(signal, context, original_transform)

    started = perf_counter()
    result = dict(complete=False, name=name, factors=FACTORS[name], ordinary_information_diagnostic=True,
        privileged=name != 'neither', NOT_fair_method_comparison=True, original_theory=False,
        independent_superiority=False, new_training=0)
    try:
        with patch.object(native_factory, 'ADMISSION_ENABLED', False), \
             patch.object(native_runner, 'JOBS', JOBS), \
             patch.object(parent, 'BufferedScenario', RoutedScenario), \
             patch.object(native_factory.AdmissionSignal, 'transform', transform), \
             patch.object(instance, 'branch_rollout_by_code', cap_branch(old_branch, branches, 600)):
            with external.installed(parent, output, external.project_with_restoration, JOBS[name]) as (policies, specs, delegate):
                native_runner.run(name)
                assert len(policies) == len(specs) == len(controller.CREATED) == 1
                assert policies[0].delegate.calls == len(policies[0].rows) == 600
        wrapper = controller.CREATED[0]
        assert authority.controls == list(range(600)) and authority.phase is None
        assert wrapper.calls == wrapper.controller.model_inputs_verified == len(authority.model_rows) == 600
        assert len(wrapper.records) == len(wrapper.controller.refinements) == len(wrapper.controller.validation_rows) == 600
        verify()
        result.update(complete=True, root_calls=600, actual_MPC_inputs_verified=600,
            root_phase_routing_enabled=True, outer_reader_never_privileged=True,
            hypothetical_CMR_forks_unchanged=True)
    except Exception:
        result['failure'] = traceback.format_exc()
        raise
    finally:
        for wrapper in controller.CREATED:
            entries = [('mpc_records', wrapper.records), ('model_signals', wrapper.signal.records),
                ('pre_information_admission', wrapper.signal.admission_records), ('actual_qp_parameters', wrapper.delegate.rows),
                ('refinement', wrapper.controller.refinements), ('validation', wrapper.controller.validation_rows),
                ('capture_bridge_trace', wrapper.bridge.rows)]
            for key, rows in entries:
                save_rows(output, key, rows)
            write(output/'timing.json', wrapper.controller.timing_rows)
            write(output/'capture_events.json', wrapper.bridge.events)
            plans = output/'capture_plans'
            plans.mkdir(exist_ok=True)
            for item in wrapper.bridge.plans:
                np.savez_compressed(plans/f"scene{item['episode']:02d}_root{item['root']:03d}.npz",
                    commands=item['commands'], horizon=item['horizon'], **item['context'])
        for key, rows in (('phase_parameter_reads', authority.reader_rows), ('prediction_parameters', authority.model_rows),
                          ('tube_availability', authority.tube_rows), ('PRIVATE_current_parameters', authority.private_rows)):
            save_rows(output, key, rows)
        write(output/'CMR_branch_work.json', branches)
        result.update(elapsed_seconds=perf_counter()-started, private_parameter_reads=len(authority.private_rows),
                      completed_root_control_count=len(authority.controls))
        write(output/'result.json', result)
        print(result, flush=True)
