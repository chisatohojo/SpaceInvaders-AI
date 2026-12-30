"""Dense per-stratum slot lists with swap-delete. Labels never enter the network."""
from collections import deque
from time import perf_counter_ns
import numpy as np
import torch
from phase25.learner import Replay,Pending


def histogram(tags,uses):
    # One (stage group, remaining count) code per slot. Bin zero means ordinary.
    if not len(tags):
        return []
    pairs,n=np.unique(uses.astype(np.int64)*14+tags,return_counts=True)
    return [[int(x%14),int(x//14),int(count)] for x,count in zip(pairs,n)]


class Ring(Replay):
    def __init__(self,seed,target,capacity=100000):
        if target not in (.1,.2):
            raise ValueError("target")
        super().__init__(512,capacity)
        self.target=target
        self.random=np.random.default_rng([seed,211])
        self.index=np.empty((2,capacity),dtype=np.int32)
        self.position=np.full(capacity,-1,dtype=np.int32)
        self.count=[0,0]
        self.tags=np.zeros(capacity,dtype=np.int8)
        self.uses=np.zeros(capacity,dtype=np.int32)
        self.registered=np.zeros(14,np.int64)
        self.inventory=np.zeros(14,np.int64)
        self.exposure=np.zeros(14,float)
        self.sampled=np.zeros(14,np.int64)
        self.batches=self.empty=self.natural=self.limited=self.short=self.missing=0
        self.requested=self.duplicate=self.late_duplicate=self.label_ns=self.draw_ns=0
        self.retired_tags=np.zeros(100064,np.int8)
        self.retired_uses=np.zeros(100064,np.int32)
        self.retired=0
        self.blocks=[]

    def classify(self,i,tags):
        for slot,tag in zip(i.tolist(),tags.tolist(),strict=True):
            group=int(tag%7!=0)
            pos=int(self.position[slot])
            if pos>=0:
                old=int(self.tags[slot]%7!=0)
                if old==group:
                    continue
                self.count[old]-=1
                tail=self.index[old,self.count[old]]
                self.index[old,pos]=tail
                self.position[tail]=pos
            pos=self.count[group]
            self.position[slot]=pos
            self.index[group,pos]=slot
            self.count[group]+=1
        self.tags[i]=tags

    def append(self,obs,a,r,nxt,terminal,length):
        if len(a)>self.capacity:
            raise ValueError("Append exceeds ring size")
        i=(self.total+np.arange(len(a)))%self.capacity
        start=perf_counter_ns()
        # Start of the actual stored prefix, latest of the four 128-byte observations.
        left=np.rint(obs[:,17-128]*255).astype(np.int16)
        tags=np.where((left>=1)&(left<=6),left,0).astype(np.int8)+7*np.asarray(self.later,dtype=np.int8)
        old=i[self.position[i]>=0]
        if len(old):
            end=self.retired+len(old)
            self.retired_tags[self.retired:end]=self.tags[old]
            self.retired_uses[self.retired:end]=self.uses[old]
            self.retired=end
            self.inventory-=np.bincount(self.tags[old],minlength=14)
        self.uses[i]=0
        self.classify(i,tags)
        added=np.bincount(tags,minlength=14)
        self.inventory+=added
        self.registered+=added
        self.label_ns+=perf_counter_ns()-start
        super().append(obs,a,r,nxt,terminal,length)

    def validate(self):
        n=min(self.capacity,self.total)
        assert sum(self.count)==n
        for k,m in enumerate(self.count):
            i=self.index[k,:m]
            assert ((i>=0)&(i<n)).all() and np.array_equal(self.position[i],np.arange(m))
            assert ((self.tags[i]%7!=0)==k).all()
        r=self.data[0][:n,17-128]
        assert np.array_equal(self.tags[:n]%7,np.where((r>=1)&(r<=6),r,0))
        assert np.array_equal(self.inventory,np.bincount(self.tags[:n],minlength=14))
        assert self.registered.sum()==self.total and self.sampled.sum()==32*self.batches

    def draw(self):
        rng=self.random
        ordinary,late=self.count
        n=ordinary+late
        if not n:
            raise ValueError("Empty ring")
        self.batches+=1
        self.exposure+=self.inventory/n
        if late>=self.target*n:
            self.natural+=1
            i=rng.integers(n,size=32)
        else:
            wanted=(3+int(rng.random()<.2)) if self.target==.1 else (6+int(rng.random()<.4))
            self.requested+=wanted
            take=min(late,wanted)
            self.missing+=wanted-take
            self.short+=int(take<wanted)
            if not late:
                self.empty+=1
                i=rng.integers(n,size=32)
            else:
                self.limited+=int(take<wanted)
                i=np.empty(32,dtype=np.int64)
                i[:take]=self.index[1,rng.choice(late,size=take,replace=False)]
                i[take:]=self.index[0,rng.integers(ordinary,size=32-take)]
        rng.shuffle(i)
        return i

    def batch(self,rng):
        # Preserve uniform replay's calls on the exploration stream, independently of quota.
        rng.integers(0,min(self.total,self.capacity),size=32)
        start=perf_counter_ns()
        i=self.draw()
        self.draw_ns+=perf_counter_ns()-start
        self.i=i
        self.duplicate+=32-len(set(i.tolist()))
        if self.count[1]>=self.target*min(self.total,self.capacity):
            late=i[self.tags[i]%7!=0]
            self.late_duplicate+=len(late)-len(set(late.tolist()))
        self.sampled+=np.bincount(self.tags[i],minlength=14)
        np.add.at(self.uses,i,1)
        s,a,r,ns,end,k=[torch.from_numpy(v[i]) for v in self.data]
        return s.float().div_(255),a,r,ns.float().div_(255),end,k.long()

    def metrics(self):
        late=lambda v:v[1:7].sum()+v[8:].sum()
        share=float(late(self.sampled)/max(1,self.batches*32))
        exposure=float(late(self.exposure)/max(1,self.batches))
        return dict(late_target=self.target,late_count=self.count[1],stock=self.count[1]/max(1,sum(self.count)),
            observed=share,lift=share/exposure if exposure else None,shortage=self.short/max(1,self.batches),
            reuse=float(late(self.sampled)/max(1,late(self.registered))))

    def flush(self,step):
        self.validate()
        self.blocks.append(dict(step=step,**self.metrics(),batches=self.batches,empty=self.empty,
            natural=self.natural,limited=self.limited,short=self.short,requested=self.requested,
            missing=self.missing,duplicate=self.duplicate,late_duplicate=self.late_duplicate,
            registered=self.registered.tolist(),inventory=self.inventory.tolist(),
            exposure=self.exposure.tolist(),sampled=self.sampled.tolist(),
            evicted=histogram(self.retired_tags[:self.retired],self.retired_uses[:self.retired])))
        self.retired=0

    def report(self):
        n=min(self.total,self.capacity)
        return dict(blocks=self.blocks,active=histogram(self.tags[:n],self.uses[:n]),
                    label_seconds=self.label_ns/1e9,draw_seconds=self.draw_ns/1e9)


class Stages(Pending):
    """Only for reporting stage 1 vs later. The binary stratum is computed in Ring.append."""
    def __init__(self,n,horizon,gamma):
        super().__init__(n,horizon,gamma)
        self.later=np.zeros(n,bool)
        self.stages=[deque() for _ in range(n)]

    def push(self,buffer,obs,actions,rewards,nxt,term,trunc):
        done=term|trunc
        report=[]
        for i,q in enumerate(self.stages):
            q.append(self.later[i])
            while q and (len(q)==self.horizon or done[i]):
                report.append(q.popleft())
        self.later|=(obs[:,17-128]==0)&(nxt[:,17-128]>0)
        self.later[done]=False
        buffer.later=report
        super().push(buffer,obs,actions,rewards,nxt,term,trunc)
        assert all(len(x)==len(y) for x,y in zip(self.stages,self.queues))
