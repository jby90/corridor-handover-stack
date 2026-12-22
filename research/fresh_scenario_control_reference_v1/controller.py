import time
from dataclasses import replace
import numpy as np
import torch
from research.fresh_scenario_control_reference_v1.common import ROOT
from research.gradient_mpc_reference_v1 import controller as frozen
from research.gradient_mpc_reference_v1.controller import Controller as OriginalController
from research.mppi_transfer_reference_v1.adapter import CalibratedProposal
from research.mppi_transfer_reference_v1.common import selected_config
from research.refinement_graph_reference_v1.graph_device import Engine, frozen_rollout
from research.mppi_solver_diagnostic_v1.model import KEYS
from research.inner_scenario_generalization_v1.model import shocks, evaluate
from research.inner_scenario_generalization_v1.analysis.fresh_control import choose


MODE = 'raw1024'
CREATED = []
VALIDATION_REPLICAS = 32
VALIDATION_SEED = 2026110441


def candidates(selected, shifted, nominal):
    assert selected.shape == shifted.shape
    repeated = np.repeat(nominal[:, None], selected.shape[1], axis=1)
    return np.stack((selected, shifted, repeated, np.zeros_like(selected)), axis=1)


def selected_plans(plans, samples):
    choice = choose(samples.astype(np.float64))
    return plans[np.arange(len(plans)), choice].copy(), choice


def work(samples, validation):
    return dict(control_sample_rollouts=samples * 4,
        refinement_forward_only_rollouts=13 * 4, refinement_gradient_rollouts=8 * 4,
        validation_rollouts=4 * VALIDATION_REPLICAS if validation else 0,
        sampling_plus_validation_rollouts=samples * 4 + (4 * VALIDATION_REPLICAS if validation else 0),
        auxiliary_setup_and_bookkeeping_not_in_these_counts=True)


class Controller(OriginalController):
    def __init__(self, environments, *, samples, validation=False, device='cuda:0'):
        config = replace(selected_config(), samples=samples)
        super().__init__(environments, config, device=device, known_healthy=False)
        self.validation = bool(validation)
        self.engine = Engine()
        self.validation_generator = torch.Generator(device=self.device).manual_seed(VALIDATION_SEED) if validation else None
        self.validation_rows, self.validation_rng_rows, self.timing_rows = [], [], []

    def command(self, context):
        if set(context) != set(KEYS):
            raise ValueError('Only original thirteen public model fields allowed')
        started = time.perf_counter()
        e, m, h = self.E, self.config.replicas, self.config.horizon
        with torch.no_grad():
            before = self.optimizer.U.detach().clone() if self.started else torch.as_tensor(
                context['nominal'], device=self.device, dtype=torch.float32).reshape(e, 10).repeat_interleave(m, 0)[:, None].repeat(1, h, 1)
            shifted = torch.roll(before, -1, dims=1)
            shifted[:, -1] = self.optimizer.u_init
            shifted = shifted.reshape(e, m, h, 5, 2)[:, 0].clamp(-1, 1).cpu().numpy().copy()
        if frozen.rollout is not frozen_rollout:
            raise RuntimeError('Refinement rollout binding already owned')
        try:
            frozen.rollout = self.engine.run
            answer = super().command(context)
        finally:
            frozen.rollout = frozen_rollout
        planning_done = time.perf_counter()
        with torch.no_grad():
            pre = self.optimizer.U.reshape(e, m, h, 5, 2)[:, 0].cpu().numpy().copy()
        source_rng = self.rng.clone()
        final = pre.copy()
        means = np.zeros((e, 4), np.float64)
        choice = np.zeros(e, np.int64)
        if self.validation:
            prior_rng = self.validation_generator.get_state().cpu().numpy().copy()
            plans = candidates(pre, shifted, context['nominal'])
            held, noise = shocks(context, VALIDATION_REPLICAS, h, self.validation_generator, self.device)
            values = evaluate(context, plans, held, noise, self.device)
            means = values.astype(np.float64).mean(1)
            final, choice = selected_plans(plans, values)
            with torch.no_grad():
                self.optimizer.U = torch.as_tensor(final, device=self.device).reshape(e, h, 10).repeat_interleave(m, 0).clone()
            self.validation_rng_rows.append(prior_rng)
        assert torch.equal(source_rng, self.rng)
        self.validation_rows.append(dict(root=np.full(e, len(self.validation_rows)),
            evaluated=np.full(e, self.validation), choice=choice, validation_means=means,
            pre_validation_plan=pre, final_plan=final))
        self.timing_rows.append(dict(controller_seconds=time.perf_counter() - started,
            original_planning_seconds=planning_done - started,
            post_planning_seconds=time.perf_counter() - planning_done))
        return (final[:, 0].copy(), 0.) if self.validation else answer


class Proposal(CalibratedProposal):
    def __init__(self, scenario, delegate, enabled, world):
        super().__init__(scenario, delegate, False, world)
        assert enabled
        self.enabled = True
        self.controller = Controller(self.E, samples=1024 if MODE == 'raw1024' else 992,
            validation=MODE == 'validated992')
        CREATED.append(self)
