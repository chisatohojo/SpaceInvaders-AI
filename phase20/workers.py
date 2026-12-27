from functools import partial
import gymnasium as gym
from phase1.env import Invaders, shape_reward
from phase1.settings import Config


class Lane(Invaders):
    """Disjoint, deterministic episode seeds per worker. Reconstruct a partial episode on resume."""
    def __init__(self, seed, stride, prefix, observation="O1", reward="R0"):
        super().__init__(Config(observation=observation,reward=reward))
        self.next_seed = seed
        self.stride = stride
        self.prefix = prefix

    def reset(self, *, seed=None, options=None):
        self.total_reward=0.
        obs, _ = super().reset(seed=self.next_seed)
        self.next_seed += self.stride
        for a in self.prefix:
            obs, _, _, _, _ = self.step(a)
        self.prefix = ()
        return obs, {}

    def _info(self, delta=0, lost=0, *args):
        if self.config.reward!="R0":
            self.total_reward+=shape_reward(self.config,delta,lost)
        if not self.done:
            return {}
        return dict(score=self.score, kills=self.kills, seconds=self.frames/60, stage=self.stage,
                    clears=self.clears, seed=self.episode_seed,
                    **({"reward_sum":self.total_reward} if self.config.reward!="R0" else {}))


def vector(seeds, prefixes, observation="O1", reward="R0"):
    return gym.vector.AsyncVectorEnv(
        [partial(Lane, seed, len(seeds), prefix, observation,reward) for seed, prefix in zip(seeds, prefixes)],
        context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
