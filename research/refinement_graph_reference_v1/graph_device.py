"""Explicit device-owned capture streams; original failed version is retained."""
import copy
import time
import torch
from research.refinement_graph_reference_v1.graph import Runner as OldRunner, Engine as OldEngine, TENSORS, frozen_rollout


class Runner(OldRunner):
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
            with torch.cuda.graph(self.without_gradient, stream=stream), torch.no_grad():
                self.value = frozen_rollout(self.model, self.state, self.plan, prior)
            with torch.cuda.graph(self.with_gradient, stream=stream), torch.enable_grad():
                self.plan.grad.zero_()
                self.gradient_value = frozen_rollout(self.model, self.state, self.plan, prior)
                self.gradient_value.sum().backward()
            torch.cuda.synchronize(state.device)
        self.setup_seconds = time.perf_counter()-started
        self.calls = dict(forward_only=0, forward_with_gradient=0)


class Engine(OldEngine):
    def run(self, model, state, plan, prior=0., components=False):
        if not components:
            key = (state.device, state.dtype, tuple(state.shape), tuple(plan.shape), model.E, model.M, model.H, float(prior))
            if key not in self.runners:
                self.runners[key] = Runner(model, state, plan, prior)
        return super().run(model, state, plan, prior, components)
