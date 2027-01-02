"""Re-use the exact Phase 2.14 update path. No new policy inputs or reward terms."""
from functools import partial
from hashlib import sha256
import torch
from phase214.learner import Learner as Previous,Study as Protocol
from phase214.features import encode
from .workers import vector
from . import CONFIG,METHODS


def fingerprint(agent):
    with torch.no_grad():
        w=agent.online.shared.weight
        parts=[(v[:,:512] if k=="shared.weight" else v).contiguous().numpy().tobytes()
               for k,v in agent.online.state_dict().items()]
        return dict(common=sha256(b"".join(parts)).hexdigest(),
            extra_norm=w[:,512:].norm().item(),torch_rng=sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            numpy_rng=sha256(repr(agent.rng.bit_generator.state).encode()).hexdigest(),
            actions=sha256(agent.actions).hexdigest())


class Learner(Previous):
    def __init__(self,seed,n,code="LR1",*,experiment):
        if experiment not in METHODS:
            raise ValueError(experiment)
        super().__init__(seed,n,code,experiment=experiment)
        self.config=dict(CONFIG,input_spec=self.input_spec,layers=CONFIG["layers"][experiment],
                         parameters=self.input_spec["parameters"])
        self.initial={"zero":fingerprint(self)}

    def act(self,obs):
        if self.steps in (0,10000):
            x=encode(obs,self.method)
            with torch.no_grad():
                q=self.online(torch.from_numpy(x))
            entry=fingerprint(self)
            entry.update(ram=sha256(obs.tobytes()).hexdigest(),q=q.tolist(),greedy=q.argmax(1).tolist())
            self.initial[str(self.steps)]=entry
        return super().act(obs)

    @torch.no_grad()
    def measure(self,q,clipped):
        super().measure(q,clipped)
        if not clipped:
            m=self.online
            h=m.shared(m.current).relu()
            v=m.value[1](m.value[0](h))
            a=m.advantage[1](m.advantage[0](h))
            for name,x in (("shared",h),("v_hidden",v),("a_hidden",a),("value",m.value[2](v)),
                           ("advantage",m.advantage[2](a)),("q",q)):
                self.sample[name+"_activation"]=x.abs().mean().item()

    def update(self):
        result=super().update()
        if self.updates==1:
            self.initial["update1"]=dict(fingerprint(self),**self.first,step=self.steps)
        return result

    def state(self):
        return dict(super().state(),initial=self.initial)

    def restore(self,s):
        super().restore(s)
        self.initial=s["initial"]


class Study(Protocol):
    def factory(self,*args):
        self.agent=Learner(*args,experiment=self.experiment)
        self.config=self.agent.config
        self.vector=partial(vector,base=args[0])
        if self.pilot:
            self.agent.timer=self.agent.buffer.timer=dict.fromkeys(
                "env policy features_policy features_batch extract update checkpoint".split(),0.)
        self.count=0
        self.first=self.second=self.third=self.kills=0
        self.highest=1
        return self.agent

    def timing(self,f,meta,offset):
        # Bypass the full-history scan of the predecessor; keep only incremental counters.
        from phase28.learner import Study as Base
        Base.timing(self,f,meta,offset)
        for g in meta["games"][self.count:]:
            self.first+=int(g["clears"]>=1)
            self.second+=int(g["clears"]>=2)
            self.third+=int(g["playable"]>=3)
            self.highest=max(self.highest,g["playable"])
            self.kills=max(self.kills,g["kills"])
        self.count=len(meta["games"])
        f.update(first_count=self.first,cleared2_count=self.second,third=self.third,
                 max_kills=self.kills,playable=self.highest)
        if self.pilot and f["step"]==10000:
            self.agent.timer.update(dict.fromkeys(self.agent.timer,0.))
