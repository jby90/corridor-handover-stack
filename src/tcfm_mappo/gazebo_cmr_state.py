"""Single-episode CMR temporal state for measured-feedback execution."""
import torch

from scripts.counterfactual_mode_release import LivenessMonitor


class GazeboCMRState:
    def __init__(self,commitment=10,window=50,minimum_progress=.02):
        self.commitment = commitment
        self.monitor = LivenessMonitor(1,window=window,minimum_progress=minimum_progress)
        self.remaining = 0
        self.selected_code = 0
        self.recovering = False
        self.healthy_count = 0
        self.last = None

    def begin(self,step,stage,distance,completed=False):
        stalled,progress = self.monitor.observe(torch.tensor([step]),torch.tensor([stage]),
                                                torch.tensor([distance],dtype=torch.float32))
        stalled,progress = bool(stalled[0]),float(progress[0])
        if self.recovering:
            self.healthy_count = self.healthy_count+1 if not stalled else 0
        if self.recovering and self.healthy_count>=self.commitment:
            self.recovering,self.selected_code = False,0
        query = (not completed and self.remaining==0 and
                 ((not self.recovering and stalled) or self.recovering))
        self.last = dict(step=step,stage=stage,distance=distance,stalled=stalled,
            rolling_progress=progress,query=query,recovering=self.recovering,
            selected_code=self.selected_code,remaining=self.remaining,healthy_count=self.healthy_count)
        return dict(self.last)

    def select(self,code):
        if not self.last or not self.last["query"] or not 0<=code<=15:
            raise ValueError("selection requires a current query and valid code")
        self.selected_code,self.remaining,self.recovering,self.healthy_count = code,self.commitment,True,0
        self.last.update(selected_code=code,remaining=self.remaining,recovering=True,healthy_count=0)

    @property
    def active_code(self):
        return self.selected_code if self.recovering else 0

    def after_action(self):
        if self.recovering:
            self.remaining = max(0,self.remaining-1)

