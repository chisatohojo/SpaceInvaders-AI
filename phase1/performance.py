"""Measure the same synchronous vector loop with and without a tiny CPU learner."""
import subprocess
import threading
from statistics import mean
from time import perf_counter

import numpy as np
import psutil

from .env import vector
from .reports import chart, folder, table
from .settings import SEEDS


class Learner:
    """Disposable throughput probe. No persistent weights or evaluation seeds."""
    def __init__(self):
        from phase20.common import DEFAULT_GAMMA
        self.gamma=DEFAULT_GAMMA
        import torch
        from torch import nn
        self.t = torch
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.net = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128),
                                 nn.ReLU(), nn.Linear(128, 6))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-4)
        self.buf = [np.empty((4096, *shape), dtype=dtype) for shape, dtype in
                    [((128,), np.float32), ((), np.int64), ((), np.float32),
                     ((128,), np.float32), ((), np.float32)]]
        self.total = self.updates = 0
        self.rng = np.random.default_rng(42)

    def act(self, obs):
        with self.t.no_grad():
            return self.net(self.t.from_numpy(obs)).argmax(1).numpy()

    def learn(self, states, actions, rewards, next_states, done):
        idx = (self.total + np.arange(len(actions))) % 4096
        for dst, data in zip(self.buf, (states, actions, rewards, next_states, done)):
            dst[idx] = data
        before = self.total
        self.total += len(actions)
        for _ in range(self.total // 4 - before // 4):
            batch = self.rng.integers(min(self.total, 4096), size=32)
            s, a, r, ns, end = (self.t.from_numpy(v[batch]) for v in self.buf)
            with self.t.no_grad():
                target = r + self.gamma * (1 - end) * self.net(ns).amax(1)
            q = self.net(s).gather(1, a[:, None]).squeeze(1)
            loss = self.t.nn.functional.smooth_l1_loss(q, target)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self.updates += 1


def monitor(stop, samples):
    root = psutil.Process()
    psutil.cpu_percent()
    while not stop.wait(0.35):
        processes = [root] + root.children(recursive=True)
        rss = 0
        for proc in processes:
            try:
                rss += proc.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        cpu = psutil.cpu_percent()
        try:
            gpu, vram = map(int, subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"], timeout=2, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).strip().split(","))
        except (OSError, ValueError, subprocess.SubprocessError):
            gpu = vram = None
        samples.append((cpu, rss / 2**20, gpu, vram))


def measure(n, seconds, learner):
    rng = np.random.default_rng(42)
    env = vector(n)
    samples = []
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop, samples), daemon=True)
    try:
        obs, _ = env.reset(seed=list(SEEDS["train"][:n]))
        for _ in range(36):
            a = rng.integers(6, size=n)
            nxt, r, term, trunc, _ = env.step(a)
            if learner:
                learner.learn(obs, a, r, nxt, term | trunc)
            obs = nxt
        steps = 0
        base = learner.updates if learner else 0
        thread.start()
        start = perf_counter()
        while perf_counter() - start < seconds:
            a = learner.act(obs) if learner else rng.integers(6, size=n)
            nxt, r, term, trunc, _ = env.step(a)
            if learner:
                learner.learn(obs, a, r, nxt, term | trunc)
            obs = nxt
            steps += n
        elapsed = perf_counter() - start
    finally:
        stop.set()
        if thread.ident:
            thread.join()
        env.close()
    speed = steps / elapsed

    def average(index):
        values = [s[index] for s in samples if s[index] is not None]
        return mean(values) if values else None

    return dict(mode="NN-CPU" if learner else "env", envs=n, steps=steps, seconds=elapsed,
                steps_s=speed, updates=learner.updates-base if learner else 0,
                samples=len(samples), cpu_pct=average(0), rss_mib=average(1),
                gpu_pct=average(2), vram_mib=average(3),
                **{f"estimate_{m}M_s": m * 1e6 / speed for m in (1, 10, 100)})


def benchmark(counts, seconds, train, path):
    if min(counts) < 1 or seconds < 1:
        raise ValueError("Counts and duration must be positive, at least 1 s")
    out = folder("performance", path)
    rows = []
    for with_nn in ([False, True] if train else [False]):
        for n in counts:
            row = measure(n, seconds, Learner() if with_nn else None)
            print(row, flush=True)
            rows.append(row)
            table(out, "performance", rows)
    chart(out/"throughput.svg", "SpaceInvaders-AI   /   O1   A2   R0",
          [(heading, [r[key] for r in rows], limit) for heading, key, limit in (
              ("Decisions / second", "steps_s", None), ("System CPU (%)", "cpu_pct", 100),
              ("Process tree RSS (MiB)", "rss_mib", None))],
          [f'{r["mode"]}   /   {r["envs"]} env' for r in rows])
    print(out)
