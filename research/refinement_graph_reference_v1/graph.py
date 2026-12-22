"""Known CUDA Graphs applied to an unchanged frozen refinement rollout."""
import copy
import time
import torch

from research.mppi_solver_diagnostic_v1.model import rollout as frozen_rollout
from research.mppi_solver_diagnostic_v1.model import ATTRS

TENSORS = (*ATTRS, 'held', 'noise', 'half', 'first', 'second')


class _Value(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, runner):
        runner.plan.copy_(plan)
        runner.with_gradient.replay()
        # Later calls overwrite graph buffers; each live output owns its VJP.
        ctx.save_for_backward(runner.plan.grad.detach().clone())
        return runner.gradient_value.detach().clone()

    @staticmethod
    def backward(ctx, weight):
        gradient, = ctx.saved_tensors
        return gradient * weight.reshape(-1, 1, 1, 1), None


class Runner:
    def __init__(self, model, state, plan, prior):
        if state.device.type != 'cuda' or model.K != 1:
            raise ValueError('Only CUDA reduced-model refinement supported')
        started = time.perf_counter()
        self.model = copy.copy(model)
        for name in TENSORS:
            setattr(self.model, name, getattr(model, name).detach().clone())
        self.state = state.detach().clone()
        self.plan = plan.detach().clone().requires_grad_(True)
        self.plan.grad = torch.zeros_like(self.plan)
        self.prior = prior
        self.without_gradient = torch.cuda.CUDAGraph()
        self.with_gradient = torch.cuda.CUDAGraph()
        with torch.cuda.device(state.device):
            stream = torch.cuda.Stream(device=state.device)
            stream.wait_stream(torch.cuda.current_stream(state.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    with torch.no_grad():
                        frozen_rollout(self.model, self.state, self.plan, prior)
                    with torch.enable_grad():
                        self.plan.grad.zero_()
                        frozen_rollout(self.model, self.state, self.plan, prior).sum().backward()
            torch.cuda.current_stream(state.device).wait_stream(stream)
            torch.cuda.synchronize(state.device)
            with torch.cuda.graph(self.without_gradient), torch.no_grad():
                self.value = frozen_rollout(self.model, self.state, self.plan, prior)
            with torch.cuda.graph(self.with_gradient), torch.enable_grad():
                self.plan.grad.zero_()
                self.gradient_value = frozen_rollout(self.model, self.state, self.plan, prior)
                self.gradient_value.sum().backward()
            torch.cuda.synchronize(state.device)
        self.setup_seconds = time.perf_counter()-started
        self.calls = dict(forward_only=0, forward_with_gradient=0)

    def update(self, model, state):
        with torch.no_grad():
            self.state.copy_(state)
            for name in TENSORS:
                getattr(self.model, name).copy_(getattr(model, name))

    def evaluate(self, model, state, plan):
        self.update(model, state)
        if plan.requires_grad and torch.is_grad_enabled():
            self.calls['forward_with_gradient'] += 1
            return _Value.apply(plan, self)
        with torch.no_grad():
            self.calls['forward_only'] += 1
            self.plan.copy_(plan)
            self.without_gradient.replay()
            return self.value.clone()


class Engine:
    def __init__(self):
        self.runners = {}
        self.fallbacks = 0

    def run(self, model, state, plan, prior=0., components=False):
        if components:
            self.fallbacks += 1
            return frozen_rollout(model, state, plan, prior, components=True)
        key = (state.device, state.dtype, tuple(state.shape), tuple(plan.shape), model.E, model.M, model.H, float(prior))
        if key not in self.runners:
            self.runners[key] = Runner(model, state, plan, prior)
        return self.runners[key].evaluate(model, state, plan)

    def audit(self):
        return dict(runners=len(self.runners), setup_seconds=sum(r.setup_seconds for r in self.runners.values()),
            captured_forward_evaluations=4*len(self.runners), captured_gradient_evaluations=4*len(self.runners),
            forward_only_calls=sum(r.calls['forward_only'] for r in self.runners.values()),
            gradient_calls=sum(r.calls['forward_with_gradient'] for r in self.runners.values()),
            components_fallbacks=self.fallbacks)
