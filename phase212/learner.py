from phase28.learner import Learner as Base,Study as Parent,parameters
from . import config
from .replay import Ring,Stages


class Learner(Base):
    def __init__(self,seed,n,code="LR1",*,replay_id):
        super().__init__(seed,n,code)
        self.config=config(replay_id)
        self.replay_id=replay_id
        self.buffer=Ring(seed,self.config["multiplier"])
        self.pending=Stages(n,3,self.discount)

    def observe(self,*args):
        results=super().observe(*args)
        if self.steps%100000==0:
            self.buffer.flush(self.steps)
        return results

    def state(self):
        return dict(super().state(),replay_id=self.replay_id)

    def restore(self,state):
        if state.get("replay_id")!=self.replay_id or state["buffer"].target!=self.config["late_target"]:
            raise ValueError("Wrong stratum quota")
        if state["buffer"].multiplier!=self.config["multiplier"]:
            raise ValueError("Wrong multiplier")
        super().restore(state)
        self.buffer.validate()
        assert self.buffer.batches==self.updates


class Study(Parent):
    def __init__(self,code):
        self.config=config(code)

    def factory(self,*args):
        self.agent=Learner(*args,replay_id=self.config["replay_id"])
        return self.agent

    def timing(self,f,meta,offset):
        super().timing(f,meta,offset)
        f.update(self.agent.buffer.metrics(),replay_id=self.agent.replay_id)
