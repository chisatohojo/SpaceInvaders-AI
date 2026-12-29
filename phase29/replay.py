"""Proportional PER. No analysis label enters the sampler, TD error or policy."""
import numpy as np
import torch
from phase25.learner import Replay
from . import PER,LIMIT

CATEGORIES=("many","middle","few","score","large","kill","near","life","first","later")
BITS=1<<np.arange(len(CATEGORIES))
EDGES=[0,1e-5,1e-4,.001,.005,.01,.05,.1,.2,.4,.6,.8,1,2,5,10,20,50,100,200,500,1000,1e100]


def beta(step):
    return .4+.6*min(1,max(0,(step-10000)/(LIMIT-10000)))


class Tree:
    def __init__(self,capacity,alpha=.6):
        self.size=1<<(capacity-1).bit_length()
        self.capacity=capacity
        self.alpha=alpha
        self.sum=np.zeros(2*self.size)
        self.low=np.full_like(self.sum,np.inf)
        self.high=np.zeros_like(self.sum)
        self.p=np.zeros(capacity)

    def put(self,i,p):
        i=np.asarray(i)
        p=np.asarray(p,dtype=float)
        if np.any((i<0)|(i>=self.capacity)) or not np.all((p>0)&np.isfinite(p)&(p<1e100)):
            raise ValueError("Invalid priority")
        self.p[i]=p
        j=i+self.size
        self.high[j]=p
        self.low[j]=self.sum[j]=p**self.alpha
        for _ in range(self.size.bit_length()-1):
            j=j>>1
            l=j*2
            r=l+1
            self.sum[j]=self.sum[l]+self.sum[r]
            self.high[j]=np.maximum(self.high[l],self.high[r])
            self.low[j]=np.minimum(self.low[l],self.low[r])

    def update(self,i,td):
        p=np.abs(np.asarray(td,dtype=float))+PER["epsilon"]
        # Collapse ties before writing leaves. Repeated entries still all contribute to loss.
        if len(set(i.tolist()))!=len(i):
            keys,inv=np.unique(i,return_inverse=True)
            out=np.zeros(len(keys))
            np.maximum.at(out,inv,p)
            i,p=keys,out
        self.put(i,p)

    def draw(self,rng,n,b):
        if not self.sum[1]:
            raise ValueError("Empty replay")
        u=rng.random(n)*self.sum[1]
        j=np.ones(n,dtype=np.intp)
        for _ in range(self.size.bit_length()-1):
            j*=2
            left=self.sum[j]
            right=(u>=left)&(self.sum[j+1]>0)
            u-=left*right
            j+=right
        mass=self.sum[j]
        if not np.all(mass>0):
            raise RuntimeError("Inactive leaf")
        # N and root mass cancel when dividing by the global maximum weight.
        return j-self.size,(self.low[1]/mass)**b


class Prioritized(Replay):
    def __init__(self,seed,capacity=100000,*,alpha=PER["alpha"]):
        super().__init__(512,capacity)
        self.tree=Tree(capacity,alpha)
        self.random=np.random.default_rng([seed,29])
        self.step=0
        self.birth=np.zeros(capacity,dtype=np.int64)
        self.uses=np.zeros_like(self.birth)
        self.tags=np.zeros_like(self.birth)
        self.blocks=[]
        self.reset_stats()

    def reset_stats(self):
        self.reg=np.zeros(len(BITS),dtype=np.int64)
        self.drawn=np.zeros_like(self.reg)
        self.retired=np.zeros(102,dtype=np.int64)
        self.n=self.batches=self.dup=self.age=self.old=0
        self.weight=self.ess=self.sample_p=0.
        self.whist=np.zeros(len(EDGES)-1,dtype=np.int64)
        self.latest=()

    def append(self,obs,a,r,nxt,terminal,length):
        i=(self.total+np.arange(len(a)))%self.capacity
        if self.total+len(i)>self.capacity:
            used=self.uses[i[self.total+np.arange(len(i))>=self.capacity]]
            np.add.at(self.retired,used.clip(max=101),1)
        self.birth[i]=self.step
        self.uses[i]=0
        self.tags[i]=self.labels
        self.reg+=((self.tags[i,None]&BITS)>0).sum(0)
        self.n+=len(i)
        self.tree.put(i,self.tree.high[1] if self.total else PER["initial"])
        super().append(obs,a,r,nxt,terminal,length)

    def batch(self,rng):
        # Keep the old exploration generator at the same position as uniform replay.
        rng.integers(0,min(self.total,self.capacity),size=32)
        i,w=self.tree.draw(self.random,32,beta(self.step))
        self.i=i
        self.w=torch.from_numpy(w.astype(np.float32))
        self.batches+=1
        self.dup+=len(i)-len(set(i.tolist()))
        self.weight+=w.sum()
        self.ess+=w.sum()**2/(w@w)
        self.sample_p+=self.tree.p[i].sum()
        self.whist+=np.bincount(np.searchsorted(EDGES,w,side="right")-1,minlength=len(self.whist))
        ages=self.step-self.birth[i]
        self.age+=ages.sum()
        self.old+=np.count_nonzero(ages>=75000)
        self.drawn+=((self.tags[i,None]&BITS)>0).sum(0)
        if hasattr(self,"measure_draw"):
            self.measure_draw(i,w)
        np.add.at(self.uses,i,1)
        s,a,r,ns,end,k=[torch.from_numpy(v[i]) for v in self.data]
        return s.float().div_(255),a,r,ns.float().div_(255),end,k.long()

    def weighted_loss(self,pred,y):
        self.tree.update(self.i,(y-pred.detach()).numpy())
        return (torch.nn.functional.smooth_l1_loss(pred,y,reduction="none",beta=1)*self.w).mean()

    def metrics(self):
        mean_is=self.weight/(32*self.batches) if self.batches else None
        if not self.batches and self.blocks:
            mean_is=self.blocks[-1]["is_mean"]
        return dict(alpha=self.tree.alpha,per_beta=beta(self.step),priority_mean=float(self.tree.p[:self.total].mean()),
                    priority_max=float(self.tree.high[1]),is_mean=mean_is)

    def flush(self):
        p=self.tree.p[:self.total]
        m=self.batches*32
        self.blocks.append(dict(step=self.step,registered=self.n,draws=m,valid=len(p),**self.metrics(),
            priority_min=float(p.min()),priority_median=float(np.median(p)),sample_p=float(self.sample_p/m),
            ess=float(self.ess/self.batches),duplicates=self.dup,age=float(self.age/m),old=int(self.old),
            inserted=self.reg.tolist(),sampled=self.drawn.tolist(),
            resident=((self.tags[:self.total,None]&BITS)>0).sum(0).tolist(),
            priority_hist=np.histogram(p,EDGES)[0].tolist(),weight_hist=self.whist.tolist(),
            reuse_evicted=self.retired.tolist(),reuse_live=np.bincount(self.uses[:self.total].clip(max=101),minlength=102).tolist()))
        self.reset_stats()
