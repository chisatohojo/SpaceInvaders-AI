"""Uniform history replay. Sample indices first, expand both ends once."""
from time import perf_counter
import numpy as np
import torch
from phase20.agent import epsilon
from phase25.learner import Replay
from phase28.learner import Learner as Original, Study as Protocol, Dueling
from . import CONFIG,spec
from .features import encode,packed


class Formation(Dueling):
    capture=False

    def __init__(self,method):
        super().__init__()
        self.method=method
        if method!="O1":
            self.shared.weight=torch.nn.Parameter(torch.nn.functional.pad(self.shared.weight,(0,144)))
            self.shared.in_features=656
        assert sum(p.numel() for p in self.parameters())==spec(method)["parameters"]

    def forward(self,x):
        if self.capture and torch.is_grad_enabled():
            self.current=x.detach()
        return super().forward(x)


class FormationReplay(Replay):
    def __init__(self,method):
        super().__init__(512)
        self.method=method
        self.timer=None

    def batch(self,rng):
        t=self.timer
        if t is not None:
            start=perf_counter()
        idx=rng.integers(0,min(self.total,self.capacity),size=32)
        s,a,r,ns,end,k=[v[idx] for v in self.data]
        if t is not None:
            now=perf_counter()
            t["extract"]+=now-start
        if self.method!="O1":
            s,ns=packed(s,self.method),packed(ns,self.method)
            if t is not None:
                t["features_batch"]+=perf_counter()-now
        s,a,r,ns,end,k=map(torch.from_numpy,(s,a,r,ns,end,k))
        return s.float().div_(255),a,r,ns.float().div_(255),end,k.long()


class Learner(Original):
    def network(self,width):
        assert width==512
        return Formation(self.method)

    def __init__(self,seed,n,code="LR1",*,experiment):
        self.method=experiment
        self.input_spec=dict(spec(experiment),train_seed=seed)
        super().__init__(seed,n,code)
        self.buffer=FormationReplay(experiment)
        self.config=dict(CONFIG,input_spec=self.input_spec)
        self.first={}
        self.timer=None
        self.audit_lives=0

    def act(self,obs):
        if self.timer is not None:
            start=perf_counter()
        x=encode(obs,self.method)
        if self.timer is not None:
            self.timer["features_policy"]+=perf_counter()-start
        return super().act(x)

    @torch.no_grad()
    def measure(self,q,clipped):
        super().measure(q,clipped)
        if clipped:
            return
        for key,sl in (("ram",slice(0,512)),("extra",slice(512,None))):
            w=self.online.shared.weight[:,sl]
            if w.numel():
                y=self.online.current[:,sl]@w.T
                self.sample.update({key+"_grad":self.online.shared.weight.grad[:,sl].norm().item(),
                    key+"_norm":w.norm().item(),key+"_abs":w.abs().mean().item(),
                    key+"_sq_dim":w.square().sum(0).mean().item(),key+"_wx":y.abs().mean().item()})

    def update(self):
        if self.timer is not None:
            start=perf_counter()
        record=(self.updates+1)%self.config["sample_updates"]==0
        w=self.online.shared.weight
        if record:
            before=w.detach().clone()
            self.online.capture=True
        result=super().update()
        if self.updates==1 and self.method!="O1":
            self.first=dict(grad=w.grad[:,512:].norm().item(),change=w.detach()[:,512:].norm().item())
            assert min(self.first.values())>0
        if record:
            self.online.capture=False
            delta=w.detach()-before
            self.samples[-1].update(ram_update=delta[:,:512].norm().item(),extra_update=delta[:,512:].norm().item())
        if self.timer is not None:
            self.timer["update"]+=perf_counter()-start
        return result

    def state(self):
        return dict(super().state(),input_spec=self.input_spec,first=self.first,
                    inputs=encode(self.history,self.method))

    def restore(self,state):
        if (state.get("input_spec")!=self.input_spec or type(state["buffer"]) is not FormationReplay
                or state["buffer"].method!=self.method or state["epsilon"]!=epsilon(state["decisions"])
                or not np.array_equal(state["inputs"],encode(state["history"],self.method))):
            raise ValueError("Formation checkpoint mismatch")
        super().restore(state)
        self.first=state["first"]


class Study(Protocol):
    def __init__(self,experiment,pilot=False):
        self.experiment=experiment
        self.pilot=pilot

    def factory(self,*args):
        self.agent=Learner(*args,experiment=self.experiment)
        self.config=self.agent.config
        if self.pilot:
            self.agent.timer=self.agent.buffer.timer=dict.fromkeys(
                "env policy features_policy features_batch extract update".split(),0.)
        return self.agent

    def timing(self,f,meta,offset):
        super().timing(f,meta,offset)
        games=meta["games"]
        recent=games[-100:]
        f.update(kpm=60*sum(g["kills"] for g in recent)/sum(g["seconds"] for g in recent) if games else None,
                 max_kills=max((g["kills"] for g in games),default=0),
                 enter_count=sum(g["stage"]>=2 for g in games),cleared2_count=sum(g["clears"]>=2 for g in games))
        if self.pilot and f["step"]==10000:
            self.agent.timer.update(dict.fromkeys(self.agent.timer,0.))
