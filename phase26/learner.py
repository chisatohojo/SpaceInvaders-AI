import torch
from phase25.learner import TemporalAgent
from . import config,rate


class ScheduledAgent(TemporalAgent):
    def __init__(self,seed,lanes,code):
        super().__init__(seed,lanes,4,3,settings=config(code))
        self.code=code
        self.samples=[]
        self.actions=bytearray()

    def observe(self,actions,*args):
        self.actions.extend(actions.tolist())
        return super().observe(actions,*args)

    @property
    def lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def set_rate(self):
        lr=rate(self.config["lr"],self.steps)
        for group in self.optimizer.param_groups:
            group["lr"]=lr

    def optimize(self,start,end):
        assert end==self.steps
        self.set_rate()
        return super().optimize(start,end)

    @staticmethod
    @torch.no_grad()
    def flat(net):
        return torch.nn.utils.parameters_to_vector(net.parameters()).double()

    def update(self):
        sample=(self.updates+1)%self.config["sample_updates"]==0
        if sample:
            before=self.flat(self.online)
        stats=super().update()
        if sample:
            after=self.flat(self.online)
            norm=before.norm().item()
            change=(after-before).norm().item()
            self.samples.append(dict(step=self.steps,update=self.updates,lr=self.lr,
                 weight_norm=norm,delta_norm=change,relative=change/norm,
                 target_distance=(after-self.flat(self.target)).norm().item()))
        return stats

    def counts(self):
        return dict(super().counts(),lr_id=self.code,lr=self.lr)

    def state(self):
        return dict(super().state(),samples=self.samples,actions=self.actions,schedule=self.config["lr"])

    def restore(self,state):
        if state.get("schedule")!=self.config["lr"] or state.get("lr_id")!=self.code:
            raise ValueError("Learning rate schedule mismatch")
        super().restore(state)
        if self.lr!=rate(self.config["lr"],self.steps):
            raise ValueError("Learning rate and environment steps disagree")
        self.samples=state["samples"]
        self.actions=state["actions"]
        if len(self.actions)!=self.steps:
            raise ValueError("Action history mismatch")
        self.set_rate()
