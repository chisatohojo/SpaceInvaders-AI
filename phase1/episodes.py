import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import ale_py
import numpy as np

from agent import Policy
from pilot import Pilot
from .env import Invaders
from .settings import Config

MODELS = {"B3": "results/policy.npy", "B4": "flight/epoch60.npz"}
BASELINES = ("B0", "B1", "B2", "B3", "B4")


def controller(env, name, seed):
    rng = np.random.default_rng(seed)
    if name == "B0":
        return lambda: int(rng.integers(len(env.codes)))
    if name == "B1":
        return lambda: env.codes.index(1)
    if name == "B2":
        fire = [env.codes.index(c) for c in (1, 12, 11)]
        return lambda: fire[rng.integers(3)]
    if env.image:
        raise ValueError("B3/B4 require RAM and cannot be used with O3")
    net = Policy(np.load(MODELS[name], allow_pickle=False)) if name == "B3" else Pilot(MODELS[name])
    return lambda: env.codes.index(net.act(env.ram.tolist()))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Trace:
    """Record requested action indices. Sticky decisions are regenerated from seed."""
    def __init__(self, env, model, weights=None):
        self.data = dict(version=1, ale=ale_py.__version__, seed=env.episode_seed,
                         config=asdict(env.config), model=model, weights=weights,
                         sha256=digest(weights) if weights else None, codes=env.codes,
                         fps=60, skip=4, actions=[], scores=[], lives=[], kills=[], stages=[])

    def add(self, env, action):
        for field, value in zip(("actions", "scores", "lives", "kills", "stages"),
                                (action, env.score, env.lives, env.kills, env.stage)):
            self.data[field].append(int(value))

    def save(self, env, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(dict(self.data, milestones=env.milestones, reason=env.reason, frames=env.frames),
                      f, separators=(",", ":"))


def run(model, seed, config, path=None, render=None):
    env = Invaders(config, render)
    try:
        env.reset(seed=seed)
        decide = controller(env, model, seed)
        if path:
            trace = Trace(env, model, MODELS.get(model))
        inference = simulation = 0.0
        while not env.done:
            start = perf_counter()
            action = decide()
            mid = perf_counter()
            env.step(action)
            inference += mid - start
            simulation += perf_counter() - mid
            if path:
                trace.add(env, action)
        if path:
            trace.save(env, path)
        return dict(model=model, seed=seed, score=env.score, kills=env.kills,
                    seconds=env.frames / 60, stage=env.stage, clears=env.clears,
                    perfect_first=int(bool(env.clears) and env.milestones[0]["losses"] == 0),
                    lives=env.lives, reason=env.reason, steps=env.steps,
                    inference_s=inference, env_s=simulation)
    finally:
        env.close()


def check_penalty(d):
    if d.get("phase")=="2.13" or d.get("reward")=="R2" or d.get("condition") in ("R2-25","R2-50"):
        pair=(d.get("reward"),d.get("life_penalty"))
        if ({"R0":("R0",0),"R2-25":("R2",25),"R2-50":("R2",50)}.get(d.get("condition"))!=pair
                or (d["config"].get("reward"),d["config"].get("life_penalty"))!=pair):
            raise ValueError("Replay penalty settings mismatch")
        if d.get("weights"):
            from phase20.evaluate import reward_of,penalty_of
            model=Path(d["weights"])
            if digest(model)!=d["sha256"] or (reward_of(model),penalty_of(model))!=pair:
                raise ValueError("Replay model mismatch")


def replay(path, render=None, capture=None):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    check_penalty(d)
    if d.get("intervention"):
        raise ValueError("参考実験・1手介入あり   watch_counterfactual_phase215.bat 専用")
    if d.get("phase") in ("2.14","2.15"):
        from phase214 import spec,digest
        from phase20.evaluate import weights
        method=d["input_spec"]["observation"]
        if d["input_spec"]!=spec(method) or (d.get("weights") and (
                digest(Path(d["weights"]))!=d["sha256"] or
                method!=getattr(weights(Path(d["weights"])),"method","O1"))):
            raise ValueError("Formation replay metadata mismatch")
    env = Invaders(Config(**d["config"]), render, capture)
    try:
        if (d["version"], d["ale"], d["codes"], d["skip"], d["fps"]) != (
                1, ale_py.__version__, list(env.codes), 4, 60):
            raise ValueError("Replay settings or ALE version mismatch")
        env.reset(seed=d["seed"])
        for i, action in enumerate(d["actions"]):
            env.step(action)
            if [env.score, env.lives, env.kills, env.stage] != [
                    d[k][i] for k in ("scores", "lives", "kills", "stages")]:
                raise ValueError(f"Replay mismatch at step {i+1}")
        if (not env.done or env.milestones != d["milestones"] or
                env.reason != d["reason"] or env.frames != d["frames"]):
            raise ValueError("Replay end mismatch")
        return dict(seed=d["seed"], steps=env.steps, score=env.score, lives=env.lives,
                    kills=env.kills, clears=env.clears, reason=env.reason)
    finally:
        env.close()
