"""Use unchanged upstream MPPI_Batched with explicit Monte Carlo cost averaging."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'.deps'),str(HERE/'upstream_retry2/src')]
from pytorch_mppi import MPPI_Batched
from research.mppi_execution_reference_v1.model import RolloutModel


@dataclass(frozen=True)
class MPPIConfig:
    horizon:int=12
    samples:int=128
    replicas:int=4
    seed:int=917401


class Controller:
    def __init__(self,environments,config=MPPIConfig(),device='cuda:0'):
        self.E,self.config=environments,config
        self.device=torch.device(device)
        self.model=RolloutModel(environments,config.replicas,config.samples,config.horizon,self.device)
        generator=torch.Generator(device=self.device).manual_seed(config.seed)
        self.rng=generator.get_state()
        self.started=False
        with self.isolated_rng():
            self.optimizer=MPPI_Batched(self.model.dynamics,self.model.cost,60,
                torch.eye(10,device=self.device)*.04,num_envs=environments*config.replicas,
                num_samples=config.samples,horizon=config.horizon,device=str(self.device),lambda_=1.,
                u_min=-torch.ones(10,device=self.device),u_max=torch.ones(10,device=self.device),
                step_dependent_dynamics=True)

    @contextmanager
    def isolated_rng(self):
        devices=[self.device.index or 0] if self.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            if self.device.type=='cuda':torch.cuda.set_rng_state(self.rng,self.device)
            else:torch.set_rng_state(self.rng)
            try:yield
            finally:
                self.rng=(torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else torch.get_rng_state()).clone()

    @torch.no_grad()
    def command(self,context):
        with self.isolated_rng():
            state=self.model.prepare(context)
            if not self.started:
                nominal=self.model.context['nominal'].reshape(self.E,10)
                self.optimizer.U=nominal.repeat_interleave(self.config.replicas,dim=0)[:,None].repeat(1,self.config.horizon,1)
                self.started=True
            action=self.optimizer.command(state).reshape(self.E,self.config.replicas,10)
            spread=(action-action[:,:1]).abs().max()
            if not torch.isfinite(action).all() or float(spread)>1e-5:
                raise RuntimeError('Nonfinite or inconsistent Monte Carlo action plans')
            return action[:,0].clamp(-1,1).reshape(self.E,5,2).cpu().numpy(),float(spread)
