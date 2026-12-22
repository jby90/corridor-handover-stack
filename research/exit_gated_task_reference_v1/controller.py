"""Frozen refinement sequence with one explicit ordinary terminal-cost switch."""
import random
from types import MethodType
import numpy as np
import torch
from research.mppi_open_calibration_v1.controller import Controller as SamplingController
from research.mppi_solver_diagnostic_v1.model import reduced, rollout
from research.exit_gated_task_reference_v1.cost import task_terminal_cost

class Controller(SamplingController):

    def __init__(self, *args, mode='task_terminal', **kwargs):
        if mode not in ('identity', 'task_terminal'):
            raise ValueError(mode)
        super().__init__(*args, **kwargs)
        self.mode = mode
        self.prior, self.steps, self.lr = (0.0, 8, 0.05)
        self.refinements = []

    def command(self, context):
        e, m, h = (self.E, self.config.replicas, self.config.horizon)
        with torch.no_grad():
            if self.started:
                before = self.optimizer.U.detach().clone()
            else:
                nominal = torch.as_tensor(context['nominal'], device=self.device, dtype=torch.float32).reshape(e, 10)
                before = nominal.repeat_interleave(m, 0)[:, None].repeat(1, h, 1)
            shifted = torch.roll(before, -1, dims=1)
            shifted[:, -1] = self.optimizer.u_init
            super().command(context)
            original = self.optimizer.U.reshape(e, m, h, 5, 2)[:, 0].detach().clamp(-1, 1).clone()
            model, state = reduced(self.model)
            if self.mode == 'task_terminal':
                if 'task_template' not in model.context:
                    raise ValueError('Missing public canonical task template')
                model.raw_cost = MethodType(task_terminal_cost, model)
            proposal_cost = rollout(model, state, original, self.prior).detach()
            assert torch.isfinite(proposal_cost).all()
            best = original.clone()
            best_cost = proposal_cost.clone()
            choice = torch.zeros(e, dtype=torch.long, device=self.device)
            starts = [shifted.reshape(e, m, h, 5, 2)[:, 0].clamp(-1, 1), model.context['nominal'][:, None].expand(-1, h, -1, -1).clamp(-1, 1), torch.zeros_like(best)]
            for index, plan in enumerate(starts, 1):
                value = rollout(model, state, plan, self.prior)
                if not torch.isfinite(value).all():
                    raise FloatingPointError('Nonfinite start objective')
                tolerance = torch.maximum(torch.full_like(value, 1e-06), best_cost.abs() * 1e-06)
                improve = value < best_cost - tolerance
                best = torch.where(improve[:, None, None, None], plan, best)
                best_cost = torch.where(improve, value, best_cost)
                choice = torch.where(improve, index, choice)
            start_cost = best_cost.clone()
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        updates = torch.zeros(e, dtype=torch.long, device=self.device)
        try:
            with torch.random.fork_rng(devices=devices), torch.enable_grad():
                variable = torch.nn.Parameter(best.clone())
                optimizer = torch.optim.Adam([variable], lr=self.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, foreach=False, fused=False)
                for _ in range(self.steps):
                    optimizer.zero_grad(set_to_none=True)
                    objective = rollout(model, state, variable, self.prior)
                    objective.sum().backward()
                    if variable.grad is None or not torch.isfinite(variable.grad).all():
                        raise FloatingPointError('Nonfinite refinement gradient')
                    optimizer.step()
                    with torch.no_grad():
                        variable.clamp_(-1, 1)
                        value = rollout(model, state, variable, self.prior)
                        if not torch.isfinite(value).all():
                            raise FloatingPointError('Nonfinite refinement objective')
                        tolerance = torch.maximum(torch.full_like(value, 1e-06), best_cost.abs() * 1e-06)
                        improve = value < best_cost - tolerance
                        best = torch.where(improve[:, None, None, None], variable.detach(), best)
                        best_cost = torch.where(improve, value, best_cost)
                        updates += improve.long()
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        with torch.no_grad():
            checked = rollout(model, state, best, self.prior)
            tolerance = torch.maximum(torch.full_like(checked, 1e-06), proposal_cost.abs() * 1e-06)
            if (checked > proposal_cost + tolerance).any():
                raise RuntimeError('Forecast objective guard failed')
            if not torch.isfinite(best).all() or float(best.abs().max()) > 1.0:
                raise RuntimeError('Invalid selected plan')
            self.optimizer.U = best.detach().reshape(e, h, 10).repeat_interleave(m, 0).clone()
            self.refinements.append(dict(proposal_cost=proposal_cost.cpu().numpy().copy(), initial_best_cost=start_cost.cpu().numpy().copy(), selected_cost=checked.cpu().numpy().copy(), initial_choice=choice.cpu().numpy().copy(), accepted_steps=updates.cpu().numpy().copy(), first_command_delta=torch.linalg.vector_norm(best[:, 0] - original[:, 0], dim=(-1, -2)).cpu().numpy().copy()))
            return (best[:, 0].cpu().numpy().copy(), 0.0)
