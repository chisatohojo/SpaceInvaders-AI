from collections import deque
from functools import partial

import ale_py as ap
import gymnasium as gym
import numpy as np
from PIL import Image

from agent import game
from .settings import Config, SEEDS

CODES = {
    "A1": (ap.Action.FIRE, ap.Action.LEFTFIRE, ap.Action.RIGHTFIRE),
    "A2": (ap.Action.NOOP, ap.Action.FIRE, ap.Action.LEFT, ap.Action.RIGHT,
           ap.Action.LEFTFIRE, ap.Action.RIGHTFIRE),
}
STRUCTURED_SIZE = 1 + 3 + 36 + 6 + 216 + 2


def structured(r, lives, stage):
    # Native coordinates, including the observed idle projectile value 246.
    # No aiming or dodging heuristics. See phase1/probe.py.
    formation = np.unpackbits(r[18:24, None], axis=1, bitorder="little")[:, :6]
    walls = np.unpackbits(r[43:70])
    return np.concatenate((r[[28, 26, 16, 17]] / [255, 255, 255, 36],
                           formation.ravel(), r[[83, 81, 84, 82, 87, 85]] / 255,
                           walls, [min(1, lives / 3), min(1, stage / 255)]), dtype=np.float32)


def shape_reward(config, delta, lost):
    if config.reward == "R3":
        return delta / 16.0
    if config.reward == "R1":
        return float(np.sign(delta))
    return float(delta - (config.life_penalty * lost if config.reward == "R2" else 0))


class Invaders(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(self, config=Config(), render_mode=None, capture=None):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(render_mode)
        self.config, self.render_mode, self.capture = config, render_mode, capture
        self.codes = tuple(map(int, CODES[config.actions]))
        self.action_space = gym.spaces.Discrete(len(self.codes))
        self.image = config.observation == "O3"
        self.per_frame = self.image or render_mode is not None or capture is not None
        if self.image:
            self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
        else:
            size = 128 if config.observation == "O1" else STRUCTURED_SIZE
            self.observation_space = gym.spaces.Box(0, 1, (size,), np.float32)
        self.window = self.ale = None
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(SEEDS["train"].start, SEEDS["train"].stop))
        self.episode_seed = int(seed)
        self.ale = game(seed, self.config.sticky, skip=1 if self.per_frame else 4)
        if not set(self.codes).issubset(map(int, self.ale.getMinimalActionSet())):
            raise RuntimeError("ALE action mismatch")
        self.ram = self.ale.getRAM()
        self.remaining = int(self.ram[17])
        self.lives = self.ale.lives()
        self.steps = self.score = self.clears = self.kills = self.frames = 0
        self.start_frame = self.ale.getEpisodeFrameNumber()
        self.stage = 1
        self.losses = 0
        self.milestones = []
        self.reason = None
        self.done = False
        if self.per_frame:
            self.previous = self.view = self.ale.getScreenRGB().copy()
            self.stack = deque(maxlen=4)
        return self._observe(), self._info()

    def _observe(self):
        if self.image:
            gray = Image.fromarray(self.view).convert("L").resize((84, 84), Image.Resampling.BOX)
            self.stack.append(np.asarray(gray))
            while len(self.stack) < 4:
                self.stack.append(self.stack[-1])
            return np.stack(self.stack)
        if self.config.observation == "O2":
            return structured(self.ram, self.lives, self.stage)
        return self.ram.astype(np.float32) / 255.0

    def _info(self, delta=0, lost=0, cleared=False, entered=False):
        if self.image:
            return {"reason": self.reason} if self.done else {}
        return dict(score=self.score, raw_reward=delta, lives=self.lives, life_lost=lost,
                    kills=self.kills, stage=self.stage, clears=self.clears, stage_clear=cleared,
                    stage_entered=entered, reason=self.reason, frames=self.frames)

    def _advance(self, code):
        if not self.per_frame:
            return int(self.ale.act(code))
        delta = 0
        for _ in range(4):
            delta += int(self.ale.act(code))
            raw = self.ale.getScreenRGB().copy()
            self.view = np.maximum(self.previous, raw)
            self.previous = raw
            if self.capture is not None:
                self.capture(self.view)
            if self.render_mode == "human":
                self.render()
            if self.ale.game_over():
                break
        return delta

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("Call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(action)
        delta = self._advance(self.codes[int(action)])
        self.frames = self.ale.getEpisodeFrameNumber() - self.start_frame
        self.score += delta
        self.steps += 1
        self.ram = self.ale.getRAM()
        lost = max(0, self.lives - self.ale.lives())
        self.losses += lost
        self.lives = self.ale.lives()
        remaining = int(self.ram[17])
        cleared = self.remaining > 0 and remaining == 0
        entered = self.remaining == 0 and remaining > 0
        if cleared:
            self.clears += 1
            self.milestones.append(dict(step=self.steps, score=self.score, lives=self.lives,
                                        losses=self.losses))
        if entered:
            self.stage += 1
        self.remaining = remaining
        self.kills = 36 * self.clears + (36 - remaining if remaining else 0)
        if self.ale.game_over():
            self.reason = "game_over"
        elif self.config.goal and self.clears >= self.config.goal:
            self.reason = "stage_goal"
        elif self.steps >= self.config.max_steps:
            self.reason = "time_limit"
        self.done = self.reason is not None
        truncated = self.reason == "time_limit"
        return (self._observe(), shape_reward(self.config, delta, lost),
                self.done and not truncated, truncated, self._info(delta, lost, cleared, entered))

    def render(self):
        if self.render_mode == "rgb_array":
            return self.view.copy()
        if self.render_mode == "human":
            import pygame as pg
            if self.window is None:
                pg.display.init()
                self.window = pg.display.set_mode((640, 630), pg.RESIZABLE)
                pg.display.set_caption("SpaceInvaders-AI | Esc to exit")
                self.clock = pg.time.Clock()
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    raise KeyboardInterrupt
            surface = pg.image.frombuffer(self.view.tobytes(), (160, 210), "RGB")
            target = pg.Rect(0, 0, 640, 630).fit(self.window.get_rect())
            self.window.fill("black")
            self.window.blit(pg.transform.scale(surface, target.size), target)
            pg.display.flip()
            self.clock.tick(60)

    def close(self):
        if self.window is not None:
            import pygame as pg
            pg.display.quit()
            self.window = None
        self.ale = None
        self.done = True


def vector(n, config=Config()):
    return gym.vector.AsyncVectorEnv([partial(Invaders, config) for _ in range(n)],
                                     context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
