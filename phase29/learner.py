from collections import deque
import numpy as np
from phase28.learner import Learner as Uniform,Study as Base,parameters
from . import CONFIG,PER
from .replay import Prioritized,beta


class Learner(Uniform):
    per=PER
    replay_type=Prioritized

    def __init__(self,seed,n,code="LR1"):
        super().__init__(seed,n,code)
        self.config=CONFIG
        self.buffer=self.replay_type(seed,alpha=self.per["alpha"])
        self.later=np.zeros(n,bool)
        self.labels=[deque() for _ in range(n)]
        self.lost=0

    def events(self,infos):
        self.lost=np.maximum(infos.get("lost",0),infos.get("final_info",{}).get("lost",0))

    def observe(self,actions,rewards,final_obs,live_obs,term,trunc):
        # Side channel only. Queue position matches phase25.Pending, including terminal tails.
        r=np.rint(self.history[:,-128:]*255).astype(np.int16)
        left=r[:,17]
        after=np.rint(final_obs[:,17]*255).astype(np.int16)
        x=r[:,28]
        near=np.zeros(len(x),bool)
        for i,j in ((83,81),(84,82)):
            near|=(r[:,j]>=70)&(r[:,j]<=94)&(r[:,i]-x>=-5)&(r[:,i]-x<=15)
        tags=((left>=19)*1+((left<=18)&(left>=7))*2+((left<=6)&(left>=1))*4+
              (rewards>0)*8+(rewards>=50)*16+(left>after)*32+near*64+
              (self.lost>0)*128+((left>0)&(after==0)&~self.later)*256+self.later*512)
        self.later|=(left==0)&(after>0)
        done=term|trunc
        self.later[done]=False
        out=[]
        for i,t in enumerate(tags.tolist()):
            q=self.labels[i]
            q.append(t)
            while q and (len(q)==3 or done[i]):
                mask=q[0]
                for event in q:
                    mask|=event&504  # bits 3..8 refer to any event in the return
                out.append(mask)
                q.popleft()
        self.buffer.labels=out
        self.buffer.step=self.steps+len(actions)
        result=super().observe(actions,rewards,final_obs,live_obs,term,trunc)
        if self.steps%100000==0:
            self.buffer.flush()
        return result

    def state(self):
        if self.buffer.tree.alpha!=self.per["alpha"]:
            raise ValueError("Tree alpha mismatch")
        return dict(super().state(),per=self.per,per_beta=beta(self.steps),later=self.later,labels=self.labels)

    def restore(self,state):
        if (state.get("per")!=self.per or state["per_beta"]!=beta(state["decisions"])
                or state["buffer"].tree.alpha!=self.per["alpha"]):
            raise ValueError("PER mismatch")
        super().restore(state)
        self.later=state["later"]
        self.labels=state["labels"]
        b=self.buffer
        p=b.tree.p[:b.total]
        if b.step!=self.steps or list(map(len,self.labels))!=list(map(len,self.pending.queues)):
            raise ValueError("PER clock or queues")
        if len(p) and (not np.all(p>0) or p.max()!=b.tree.high[1] or
                       not np.isclose((p**self.per["alpha"]).sum(),b.tree.sum[1]) or
                       not np.isclose(p.min()**self.per["alpha"],b.tree.low[1])):
            raise ValueError("Invalid PER tree")


class Study(Base):
    config=CONFIG

    def factory(self,*args):
        self.agent=Learner(*args)
        return self.agent

    def timing(self,f,meta,offset):
        super().timing(f,meta,offset)
        if self.agent.buffer.total:
            f.update(self.agent.buffer.metrics())
