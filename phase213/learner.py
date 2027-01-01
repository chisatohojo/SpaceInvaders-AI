"""Reuse M1 initialization, optimizer, exploration RNG and uniform Replay unchanged."""
from statistics import mean
import numpy as np
from phase28.learner import Learner as Original, Study as Protocol
from phase25.learner import Replay
from . import CONFIG,COST


class Learner(Original):
    def __init__(self,seed,n,code="LR1",*,experiment):
        super().__init__(seed,n,code)
        self.experiment=experiment
        self.life_penalty=COST[experiment]
        self.reward="R2" if self.life_penalty else "R0"
        self.config=dict(CONFIG,experiment=experiment,reward=self.reward,life_penalty=self.life_penalty)
        self.lost=np.zeros(n,np.int64)
        self.total_lost=0

    def events(self,infos):
        # With SAME_STEP the last transition lives under final_info.
        for item in (infos,infos.get("final_info",{})):
            if "lost" in item:
                lost=item["lost"]*item["_lost"]
                self.lost+=lost
                self.total_lost+=int(lost.sum())
        if "final_info" in infos:
            mask=infos["_final_info"]
            assert np.array_equal(infos["final_info"]["losses"][mask],self.lost[mask])
            self.lost[mask]=0

    def state(self):
        return dict(super().state(),experiment=self.experiment,life_penalty=self.life_penalty,
                    lost=self.lost,total_lost=self.total_lost)

    def restore(self,state):
        if (state.get("experiment"),state.get("life_penalty"))!=(self.experiment,self.life_penalty):
            raise ValueError("Penalty mismatch")
        if type(state["buffer"]) is not Replay:
            raise ValueError("Expected original uniform replay")
        super().restore(state)
        self.lost=state["lost"]
        self.total_lost=state["total_lost"]


class Study(Protocol):
    def __init__(self,experiment):
        self.experiment=experiment

    def factory(self,*args):
        self.agent=Learner(*args,experiment=self.experiment)
        self.config=self.agent.config
        return self.agent

    def check_start(self,a,meta):
        super().check_start(a,meta)
        assert a.total_lost==sum(g["losses"] for g in meta["games"])+sum(a.lost)

    def timing(self,f,meta,offset):
        super().timing(f,meta,offset)
        games=meta["games"][-100:]
        f.update(life_penalty=self.agent.life_penalty,losses=mean(g["losses"] for g in games) if games else None,
                 kpm=60*sum(g["kills"] for g in games)/sum(g["seconds"] for g in games) if games else None,
                 total_lost=self.agent.total_lost,total_penalty=self.agent.life_penalty*self.agent.total_lost)
