from collections import deque
import numpy as np
import torch

from phase20.agent import Agent,Buffer
from . import config
from .history import initial,transition


class Replay(Buffer):
    def __init__(self,width,capacity=100000):
        super().__init__(capacity,width=width)
        self.data.append(np.zeros(capacity,dtype=np.uint8))

    def append(self,obs,a,r,nxt,terminal,length):
        idx=(self.total+np.arange(len(a)))%self.capacity
        self.data[-1][idx]=length
        super().append(obs,a,r,nxt,terminal)

    def batch(self,rng):
        idx=rng.integers(0,min(self.total,self.capacity),size=32)
        s,a,r,ns,end,k=[torch.from_numpy(v[idx]) for v in self.data]
        return s.float().div_(255),a,r,ns.float().div_(255),end,k.long()


class Pending:
    """Every prefix ending at a boundary uses the same true final observation."""
    def __init__(self,n,horizon,gamma):
        self.queues=[deque() for _ in range(n)]
        self.horizon=horizon
        self.powers=[gamma**k for k in range(horizon)]

    def __len__(self):
        return sum(map(len,self.queues))

    def push(self,buffer,obs,actions,rewards,nxt,term,trunc):
        ready=[]
        for i,q in enumerate(self.queues):
            q.append((obs[i].copy(),actions[i],float(rewards[i])))
            boundary=term[i] or trunc[i]
            while q and (len(q)==self.horizon or boundary):
                reward=sum(p*x[2] for p,x in zip(self.powers,q))
                state,action,_=q[0]
                ready.append((state,action,reward,nxt[i],term[i],len(q)))
                q.popleft()
        if ready:
            buffer.append(*(np.asarray(column) for column in zip(*ready)))


class TemporalAgent(Agent):
    def __init__(self,seed,lanes,length,horizon,settings=None):
        self.config=settings or config(length,horizon)
        self.length=length
        self.horizon=horizon
        super().__init__(seed,True,loss_id="L0",gamma=self.config["gamma"],width=128*length,
                         replay=Replay(128*length),lr=settings["lr"]["initial"] if settings else None)
        self.pending=Pending(lanes,horizon,self.discount)
        self.factors=torch.tensor([self.discount**k for k in range(horizon+1)])
        self.decisions=0
        self.history=None

    @property
    def steps(self):
        return self.decisions

    def begin(self,obs):
        if self.history is None:
            self.history=initial(obs,self.length)
        elif not np.array_equal(self.history[:,-128:],obs):
            raise ValueError("Restored history and ALE differ")
        return self.history

    def observe(self,actions,rewards,final_obs,live_obs,term,trunc):
        nxt,live=transition(self.history,final_obs,live_obs,term|trunc)
        self.pending.push(self.buffer,self.history,actions,rewards,nxt,term,trunc)
        self.history=live
        start=self.decisions
        self.decisions+=len(actions)
        assert self.steps==self.buffer.total+len(self.pending)
        return self.optimize(start,self.steps)

    def counts(self):
        return dict(history_length=self.length,n_step=self.horizon,
                    confirmed=self.buffer.total,pending=len(self.pending))

    def state(self):
        return dict(super().state(),**self.counts(),decisions=self.steps,
                    queues=self.pending,history=self.history)

    def restore(self,state):
        if (state["history_length"],state["n_step"])!=(self.length,self.horizon):
            raise ValueError("Temporal checkpoint mismatch")
        super().restore(state)
        self.decisions=state["decisions"]
        self.pending=state["queues"]
        self.history=state["history"]
        if self.steps!=self.buffer.total+len(self.pending) or any(state[k]!=v for k,v in self.counts().items()):
            raise ValueError("Invalid transition counts")
