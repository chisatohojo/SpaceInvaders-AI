from functools import partial
import gymnasium as gym
from phase1.env import Invaders, shape_reward
from phase1.settings import Config


class Lane(Invaders):
    """Disjoint, deterministic episode seeds per worker. Reconstruct a partial episode on resume."""
    def __init__(self, seed, stride, prefix, observation="O1", reward="R0",tracking=False,life_penalty=None):
        if life_penalty is not None and (reward,life_penalty) not in (("R0",0),("R2",25),("R2",50)):
            raise ValueError("Unexpected penalty experiment")
        self.audit_penalty=life_penalty
        super().__init__(Config(observation=observation,reward=reward,
                                **({} if life_penalty is None else {"life_penalty":life_penalty})))
        self.next_seed = seed
        self.stride = stride
        self.prefix = prefix
        self.tracking = tracking

    def reset(self, *, seed=None, options=None):
        self.total_reward=self.discounted=self.raw_discounted=0.
        self.late2=0
        obs, _ = super().reset(seed=self.next_seed)
        self.next_seed += self.stride
        for a in self.prefix:
            obs, _, _, _, _ = self.step(a)
        self.prefix = ()
        return obs, {}

    def step(self,action):
        if self.audit_penalty is not None and self.stage==2 and 1<=self.remaining<=6:
            self.late2+=1
        return super().step(action)

    def _info(self, delta=0, lost=0, *args):
        if self.config.reward!="R0":
            self.total_reward+=shape_reward(self.config,delta,lost)
        extra={"lost":lost} if self.tracking and lost else {}
        if self.audit_penalty is not None and self.steps:
            factor=.99**(self.steps-1)
            self.raw_discounted+=factor*delta
            self.discounted+=factor*(delta-self.audit_penalty*lost)
            if self.done:
                if self.config.reward=="R0":
                    self.total_reward=self.score
                penalty=self.audit_penalty*self.losses
                assert self.total_reward==self.score-penalty
                extra.update(losses=self.losses,penalty=penalty,discounted=self.discounted,
                             raw_discounted=self.raw_discounted,late2=self.late2,
                             reached_late2=int(self.kills>=66),decisions=self.steps,
                             timeout=int(self.reason=="time_limit"))
                if self.config.reward=="R0":
                    extra["reward_sum"]=self.total_reward
        if not self.done:
            return extra
        return dict(score=self.score, kills=self.kills, seconds=self.frames/60, stage=self.stage,
                    clears=self.clears, seed=self.episode_seed,**extra,
                    **({"reward_sum":self.total_reward} if self.config.reward!="R0" else {}))


def vector(seeds, prefixes, observation="O1", reward="R0",tracking=False,life_penalty=None):
    return gym.vector.AsyncVectorEnv(
        [partial(Lane, seed, len(seeds), prefix, observation,reward,tracking,life_penalty) for seed, prefix in zip(seeds, prefixes)],
        context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
