"""GPU neural inference with CPU simulator interface; no retraining."""

import torch


class GpuPolicy(torch.nn.Module):
    def __init__(self,policy):
        super().__init__()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by this paired live-policy experiment")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.actor=policy.to("cuda").eval()

    def forward(self,tensordict):
        return self.actor(tensordict.to("cuda")).to("cpu")
