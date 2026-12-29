from time import perf_counter_ns
import numpy as np
import torch
from phase29.learner import Learner as Base,Study as Parent,parameters
from phase29.replay import Prioritized,Tree,EDGES,BITS
from . import config


def concentration(p):
    a=p/p.sum()
    k=max(1,len(a)//100)
    return dict(hhi=float(a@a),top_one=float(np.partition(a,-k)[-k:].sum()),peak=float(a.max()))


class TimedTree(Tree):
    elapsed=0

    def draw(self,*args):
        start=perf_counter_ns()
        result=super().draw(*args)
        self.elapsed+=perf_counter_ns()-start
        return result


class Measured(Prioritized):
    def reset_stats(self):
        super().reset_stats()
        self.mass=np.zeros(len(BITS))
        self.sample_hist=np.zeros(len(EDGES)-1,dtype=np.int64)
        self.elapsed_draw=self.elapsed_update=0

    def measure_draw(self,i,w):
        self.mass+=w@((self.tags[i,None]&BITS)>0)
        self.sample_hist+=np.bincount(np.searchsorted(EDGES,self.tree.p[i],side="right")-1,
                                      minlength=len(self.sample_hist))

    def batch(self,rng):
        start=perf_counter_ns()
        result=super().batch(rng)
        self.elapsed_draw+=perf_counter_ns()-start
        return result

    def weighted_loss(self,pred,y):
        start=perf_counter_ns()
        self.tree.update(self.i,(y-pred.detach()).numpy())
        self.elapsed_update+=perf_counter_ns()-start
        return (torch.nn.functional.smooth_l1_loss(pred,y,reduction="none",beta=1)*self.w).mean()

    def metrics(self):
        ess=self.ess/self.batches if self.batches else self.blocks[-1]["ess"] if self.blocks else None
        return dict(super().metrics(),effective=ess)

    def flush(self):
        extra=dict(weighted=self.mass.tolist(),weight_sum=float(self.weight),
                   sampled_hist=self.sample_hist.tolist(),draw_ms=self.elapsed_draw/1e6,
                   tree_ms=self.elapsed_update/1e6,**concentration(self.tree.p[:self.total]**self.tree.alpha))
        super().flush()
        self.blocks[-1].update(extra)


class Learner(Base):
    replay_type=Measured

    def __init__(self,seed,n,code="LR1",*,per_id):
        self.per_id=per_id
        cfg=config(per_id)
        self.per=cfg["per"]
        super().__init__(seed,n,code)
        self.config=cfg

    def measure_raw(self,pred,y,loss):
        raw=torch.nn.functional.smooth_l1_loss(pred,y,beta=1.)
        grads=torch.autograd.grad(raw,tuple(self.online.parameters()),retain_graph=True)
        self.sample.update(raw_loss=raw.item(),weighted_loss=loss.item(),
            raw_grad=torch.nn.utils.parameters_to_vector(grads).double().norm().item())

    def check_finite(self):
        super().check_finite()
        b=self.buffer
        if b.tree.alpha!=self.config["per"]["alpha"] or not np.isfinite(b.tree.sum[1]):
            raise ValueError("Tree settings mismatch")


class Study(Parent):
    def __init__(self,code):
        self.config=config(code)

    def factory(self,*args):
        self.agent=Learner(*args,per_id=self.config["per_id"])
        return self.agent

    def check_start(self,a,meta):
        super().check_start(a,meta)
        if a.buffer.tree.alpha!=self.config["per"]["alpha"]:
            raise ValueError("Tree alpha")
