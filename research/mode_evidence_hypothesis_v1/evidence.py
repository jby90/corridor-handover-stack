"""Mode-conditional conservative evidence; originality remains unverified."""
import math
import numpy as np
import torch

from research.execution_eprocess_reference_v1.observer import AnytimeExecutionBins, Config, log_fresh_moment
from research.mode_evidence_hypothesis_v1.decoder import ModeDecoder, ROUNDING


def fresh_log_bound(lam, lower, upper, sigma):
    return log_fresh_moment(lam, lower, upper, sigma)+lam.abs()*float(ROUNDING)


class ModeEvidence(AnytimeExecutionBins):
    def __init__(self, episodes, robots, *, decoded=True, mixture=False, fresh_only=False, device="cuda:0"):
        super().__init__(episodes, robots, Config(parameter_delta=.005 if mixture or fresh_only else .0045), device=device)
        self.decoder = ModeDecoder(episodes, robots, allow_statistical_holds=not fresh_only)
        self.decoded = decoded
        self.mixture = mixture
        self.fresh_only = fresh_only
        self.modes = []
        self.opportunities = []

    @torch.no_grad()
    def update(self, command, force_lower, force_upper):
        if self.decoded or self.fresh_only:
            mode, opportunity = self.decoder.update(command, force_lower, force_upper)
        else:
            mode = np.zeros(np.asarray(command).shape[:-1], dtype=np.int8)
            opportunity = np.zeros_like(mode, dtype=bool)
        self.modes.append(mode.copy())
        self.opportunities.append(opportunity.copy())
        command, lo, hi = [torch.as_tensor(x, dtype=self.dtype, device=self.device)
                           for x in (command, force_lower, force_upper)]
        history = self.history+[command]
        x = torch.stack([history[-1-d] if len(history) > d else torch.zeros_like(command) for d in range(4)], 2)
        x = x[:, :, :, None, None, :]
        a = x*self.gain_lower.reshape(1, 1, 1, -1, 1, 1)
        b = x*self.gain_upper.reshape(1, 1, 1, -1, 1, 1)
        lam = self.etas*x
        fresh = fresh_log_bound(lam, torch.minimum(a, b), torch.maximum(a, b), self.config.sigma_upper)
        pl = self.previous_lower[:, :, None, None, None, :]
        ph = self.previous_upper[:, :, None, None, None, :]
        held = lam*torch.where(lam >= 0, ph, pl)
        flags = torch.as_tensor(mode, device=self.device)[:, :, None, None, None, None]
        if self.mixture:
            mixed = torch.logaddexp(math.log(.15)+held, math.log(.85)+fresh)
            denominator = torch.maximum(fresh, mixed)
        else:
            denominator = torch.where(flags == 1, fresh, torch.where(flags == 2, held, torch.maximum(fresh, held)))
        observed = torch.where(lam >= 0, lo[:, :, None, None, None, :], hi[:, :, None, None, None, :])
        self.log_wealth += lam*observed-denominator
        mixture = torch.logsumexp(self.log_wealth.flatten(-2), -1)-math.log(len(self.config.etas)*2)
        self.max_log_mixture = torch.maximum(self.max_log_mixture, mixture)
        self.valid &= self.max_log_mixture <= self.log_threshold
        self.previous_lower, self.previous_upper = lo.clone(), hi.clone()
        self.history.append(command.clone())
        return dict(valid=self.valid.cpu().numpy().copy(), available_frame=len(self.history))
