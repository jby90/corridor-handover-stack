"""Explicitly restore the only state read by the pinned MPPI/Adam controller."""
import torch

from research.gradient_mpc_reference_v1.controller import Controller
from research.mppi_transfer_reference_v1.common import selected_config


def snapshot(controller):
    return dict(U=controller.optimizer.U.detach().cpu().numpy().copy(),
                rng=controller.rng.cpu().numpy().copy(), started=controller.started)


def restored(state):
    c = Controller(48, selected_config(), known_healthy=False)
    c.optimizer.U = torch.as_tensor(state['U'], device=c.device).clone()
    c.rng = torch.as_tensor(state['rng'], dtype=torch.uint8).clone()
    c.started = bool(state['started'])
    return c
