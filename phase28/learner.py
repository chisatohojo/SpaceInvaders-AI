from statistics import mean
import torch
from torch import nn
from phase20.agent import Agent
from phase26.learner import ScheduledAgent
from phase27 import Extension
from . import CONFIG,MARKS,LIMIT


class Dueling(nn.Module):
    def __init__(self,width=512):
        super().__init__()
        self.shared=nn.Linear(width,128)
        self.value=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
        self.advantage=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,6))

    @staticmethod
    def combine(v,a):
        return v+a-a.mean(dim=-1,keepdim=True)

    def forward(self,x):
        h=self.shared(x).relu()
        return self.combine(self.value(h),self.advantage(h))


def parameters():
    with torch.random.fork_rng(devices=[]):
        return {name:sum(x.numel() for x in net.parameters())
                for name,net in [("M0",Agent.network(512)),("M1",Dueling())]}


class Learner(ScheduledAgent):
    architecture="M1"
    network=Dueling
    probe=None

    def __init__(self,seed,n,code="LR1"):
        if code!="LR1":
            raise ValueError("Expected LR1")
        super().__init__(seed,n,code)
        self.config=CONFIG

    def state(self):
        return dict(super().state(),architecture=self.architecture)

    def check_finite(self):
        tensors=[*self.online.parameters(),*self.target.parameters()]
        tensors.extend(x for state in self.optimizer.state.values() for x in state.values())
        if not all(torch.isfinite(x).all() for x in tensors):
            raise FloatingPointError("Keeping last finite restart point")

    def restore(self,state):
        if state.get("architecture")!="M1":
            raise ValueError("Architecture mismatch")
        super().restore(state)

    @torch.no_grad()
    def measure(self,q,clipped):
        suffix="post" if clipped else "pre"
        for name,mod in self.online.named_children():
            grad=self.flat_grad(mod)
            self.sample[name+"_"+suffix]=grad.norm().item()
        self.sample["grad_"+suffix]=self.flat_grad(self.online).norm().item()
        if not clipped:
            self.sample.update(v=q.mean().item(),adv_sd=q.std(dim=-1,correction=0).mean().item())
            for name,p in self.online.named_parameters():
                if name.endswith(".weight"):
                    self.sample[name]=p.norm().item()

    @staticmethod
    def flat_grad(mod):
        return nn.utils.parameters_to_vector([p.grad for p in mod.parameters()]).double()

    def update(self):
        record=(self.updates+1)%self.config["sample_updates"]==0
        if record:
            self.sample={}
            self.probe=self.measure
        try:
            values=super().update()
        finally:
            self.probe=None
        if record:
            self.samples[-1].update(self.sample)
        return values


class Study:
    marks=MARKS
    limit=LIMIT
    config=CONFIG
    suspend=Extension.suspend

    def factory(self,*args):
        self.agent=Learner(*args)
        return self.agent

    def check_start(self,a,meta):
        if a.steps>LIMIT or a.updates!=max(0,a.steps-10000)//4 or a.lr!=.00005:
            raise ValueError("Invalid counters")

    def timing(self,f,meta,offset):
        games=meta["games"][-100:]
        f["clear2"]=mean(g["clears"]>=2 for g in games) if games else None
        for k in ("v","adv_sd"):
            f[k]=mean(r[k] for r in self.agent.samples[-10:]) if self.agent.samples else None
