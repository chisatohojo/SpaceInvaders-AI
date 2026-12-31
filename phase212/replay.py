"""Adaptive quotas on the Phase 2.11 ring. No priority or importance weights."""
import numpy as np
from phase211.replay import Ring as Fixed,Stages


def goal(r,multiplier):
    return max(r,min(multiplier*r,.1))


class Ring(Fixed):
    def __init__(self,seed,multiplier,capacity=100000):
        if multiplier not in (1,2,4):
            raise ValueError("multiplier")
        super().__init__(seed,.1,capacity)
        self.multiplier=multiplier
        self.zero=self.capped=self.max_reuse=0
        self.mass=self.hhi_sum=0.
        self.quota_hist=np.zeros(33,np.int64)
        self.rare_batches=self.rare_draws=0
        self.rare_exposure=self.rare_goal=0.

    def draw(self):
        ordinary,late=self.count
        n=ordinary+late
        if not n:
            raise ValueError("Empty ring")
        rng=self.random
        r=late/n
        p=goal(r,self.multiplier)
        self.mass+=p
        self.exposure+=self.inventory/n
        self.batches+=1
        if late==0 or 10*late>=n:
            self.empty+=int(not late)
            self.natural+=int(bool(late))
            i=rng.integers(n,size=32)
            take=int(np.count_nonzero(self.tags[i]%7))
            self.hhi_sum+=1/n
        else:
            self.capped+=int(10*self.multiplier*late>=n)
            x=32*p
            k=int(x)
            wanted=k+int(rng.random()<x-k)
            take=min(wanted,late)
            self.requested+=wanted
            self.missing+=wanted-take
            self.limited+=int(wanted>take)
            self.short=self.limited
            i=np.empty(32,dtype=np.int64)
            if take:
                i[:take]=self.index[1,rng.choice(late,size=take,replace=False)]
            i[take:]=self.index[0,rng.integers(ordinary,size=32-take)]
            effective=min(late/32,p)
            self.hhi_sum+=effective**2/late+(1-effective)**2/ordinary
        if 0<r<.01:
            self.rare_batches+=1
            self.rare_draws+=take
            self.rare_exposure+=r
            self.rare_goal+=p
        self.zero+=int(not take)
        self.quota_hist[take]+=1
        self.has_late=bool(take)
        rng.shuffle(i)
        return i

    def batch(self,rng):
        sample=super().batch(rng)
        if self.has_late:
            late=self.i[self.tags[self.i]%7!=0]
            self.max_reuse=max(self.max_reuse,int(self.uses[late].max()))
        return sample

    def metrics(self):
        m=super().metrics()
        return dict(m,multiplier=self.multiplier,current_goal=goal(m["stock"],self.multiplier),
                    mean_target=self.mass/max(1,self.batches),zero_rate=self.zero/max(1,self.batches),
                    max_reuse=self.max_reuse)

    def flush(self,step):
        super().flush(step)
        assert self.quota_hist.sum()==self.batches
        assert self.quota_hist@np.arange(33)==sum(n for i,n in enumerate(self.sampled) if i%7)
        self.blocks[-1].update(zero=self.zero,capped=self.capped,quota_hist=self.quota_hist.tolist(),
            hhi_sum=self.hhi_sum,rare_batches=self.rare_batches,rare_draws=self.rare_draws,
            rare_exposure=self.rare_exposure,rare_goal=self.rare_goal)
