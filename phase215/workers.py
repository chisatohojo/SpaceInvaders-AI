"""SAME_STEP reset with read-only episode diagnostics and a disjoint lane guard."""
from functools import partial
import gymnasium as gym
from phase20.workers import Lane


class Observed(Lane):
    def __init__(self,*args,base):
        super().__init__(*args)
        self.base=base

    def reset(self,**kw):
        if not self.base<=self.next_seed<self.base+100000:
            raise ValueError("Exhausted reserved training seed block")
        self.playable=1
        return super().reset(**kw)

    def step(self,a):
        self.playable=self.stage
        return super().step(a)

    def _info(self,*args):
        data=super()._info(*args)
        if self.done:
            data["playable"]=self.playable
        return data


def vector(seeds,prefixes,*args,base):
    return gym.vector.AsyncVectorEnv([partial(Observed,s,len(seeds),p,*args,base=base)
        for s,p in zip(seeds,prefixes,strict=True)],context="spawn",
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
