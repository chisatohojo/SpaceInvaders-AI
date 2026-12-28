import json
import os
import re
from pathlib import Path
import shutil
import time
from statistics import mean

import psutil

ROOT = Path("outputs/phase20")
RESULT = Path("research/phase20")
STATUS = ROOT / "progress.json"
EXPERIMENT = os.environ.get("SI_EXPERIMENT","")
if EXPERIMENT:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}",EXPERIMENT):
        raise ValueError("Use 1-48 letters, digits, underscores or hyphens for SI_EXPERIMENT")
    ROOT = ROOT / "experiments" / EXPERIMENT
    RESULT = ROOT / "results"
DEFAULT_GAMMA = 0.99
STEPS = 1_000_000
MARKS = (0, 10_000, 50_000, *range(100_000, STEPS+1, 100_000))
RUNS = {f"D{d}-S{i}": 10000000+i*1000000 for d in (0, 1) for i in (1, 2, 3)}
SETTINGS = dict(steps=STEPS, marks=list(MARKS), runs=RUNS, input="O1", actions="A2", reward="R0",
                layers=[128,128,128,6], activation="ReLU", optimizer="Adam", lr=0.0001,
                gamma=DEFAULT_GAMMA, batch=32, buffer=100000, starts=10000, frequency=4, sync=10000,
                loss="Huber", clip_norm=10, epsilon=[1,0.05,500000], skip=4, sticky=0.25,
                limit=15000, validation=[20000000,20000019], S=[30000000,30000099],
                L=[31000000,31000029])

O2_RUNS = {name.replace("-S","-O2-S"): seed for name,seed in RUNS.items()}
O2_SETTINGS = dict(SETTINGS, runs=O2_RUNS, input="O2", layers=[264,128,128,6],
                   storage="float32", parameters=51206)
O2_STATUS = Path("outputs/phase21/progress.json")
REWARD_STATUS = Path("outputs/phase22/progress.json")
REWARD_RUNS = {f"D1-{r}-S{i}": RUNS[f"D1-S{i}"] for r in ("R1","R3") for i in (1,2,3)}
INDEPENDENT = {"S": range(42100000,42100100), "L": range(42200000,42200030)}
REWARD_SETTINGS = dict(SETTINGS,runs=REWARD_RUNS,reward={r:r.split("-")[1] for r in REWARD_RUNS},
                       independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()},
                       scale=16,beta=1,parameters=33798)


LOSS_STATUS = Path("outputs/phase23/progress.json")
LOSSES = {"L0":dict(loss="smooth_l1_loss",beta=1.0),
          "L1":dict(loss="smooth_l1_loss",beta=16.0),
          "L2":dict(loss="mse_loss",beta=None)}
LOSS_RUNS = {f"D1-{k}-S{i}":RUNS[f"D1-S{i}"] for k in LOSSES for i in (1,2,3)}
LOSS_SEEDS = {"S":range(43100000,43100100),"L":range(43200000,43200100)}
LOSS_SETTINGS = dict(SETTINGS,runs=LOSS_RUNS,loss=LOSSES,reduction="mean",telemetry=True,
                     independent={k:[r.start,r.stop-1] for k,r in LOSS_SEEDS.items()},
                     common_states=[43300000,43300099],parameters=33798)


GAMMA_STATUS = Path("outputs/phase24/progress.json")
GAMMAS = {"G0": DEFAULT_GAMMA, "G1": 0.970, "G2": 0.995}
GAMMA_RUNS = {f"D1-{k}-S{i}": RUNS[f"D1-S{i}"] for k in ("G1","G2") for i in (1,2,3)}
GAMMA_SEEDS = {"S": range(44100000,44100100), "L": range(44200000,44200100)}
GAMMA_SETTINGS = dict(LOSS_SETTINGS, runs=GAMMA_RUNS, **LOSSES["L0"], loss_id="L0",
                      gamma=GAMMAS, baseline="research/phase23/D1-L0-S{1,2,3}",
                      independent={k:[r.start,r.stop-1] for k,r in GAMMA_SEEDS.items()})


def settings_for(observation,reward="R0",loss_id=None,gamma=None):
    if gamma is not None:
        if (observation,reward,loss_id)!=("O1","R0","L0") or gamma not in GAMMAS.values():
            raise ValueError("Unsupported gamma experiment")
        return dict(GAMMA_SETTINGS,gamma=gamma)
    if loss_id is not None:
        if observation!="O1" or reward!="R0":
            raise ValueError("Loss experiment requires O1 R0")
        return dict(LOSS_SETTINGS,loss_id=loss_id,**LOSSES[loss_id])
    if reward!="R0":
        if reward not in ("R1","R3") or observation!="O1":
            raise ValueError("Unexpected experiment")
        return dict(REWARD_SETTINGS,reward=reward)
    return {"O1":SETTINGS, "O2":O2_SETTINGS}[observation]


def locations(observation,phase22=False,phase23=False,phase24=False):
    if phase24:
        root=GAMMA_STATUS.parent
        if EXPERIMENT:
            root=root/"experiments"/EXPERIMENT
            return root,root/"results",GAMMA_STATUS
        return root,Path("research/phase24"),GAMMA_STATUS
    if phase23:
        root=LOSS_STATUS.parent
        if EXPERIMENT:
            root=root/"experiments"/EXPERIMENT
            return root,root/"results",LOSS_STATUS
        return root,Path("research/phase23"),LOSS_STATUS
    if phase22:
        root=REWARD_STATUS.parent
        if EXPERIMENT:
            root=root/"experiments"/EXPERIMENT
            return root,root/"results",REWARD_STATUS
        return root,Path("research/phase22"),REWARD_STATUS
    if observation=="O1":
        return ROOT, RESULT, STATUS
    root = O2_STATUS.parent
    if EXPERIMENT:
        root = root / "experiments" / EXPERIMENT
        return root, root/"results", O2_STATUS
    return root, Path("research/phase21"), O2_STATUS


def read(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:
        writer(f)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.02)


def save(path, obj):
    atomic(path, lambda f: f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                                             separators=(",", ":")).encode("utf8")))


def disk_check(root=ROOT):
    if shutil.disk_usage(".").free < 1024**3 or (root/"pause").exists():
        raise InterruptedError("pause requested or less than 1 GiB free")


def resources():
    root = psutil.Process()
    rss = 0
    for p in [root, *root.children(recursive=True)]:
        try:
            rss += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return dict(cpu=psutil.cpu_percent(), rss=rss/2**20, available=psutil.virtual_memory().available/2**20,
                disk=shutil.disk_usage(".").free/2**30)


class Progress:
    """Single writer, independent readers. All ETAs are estimates in seconds."""
    def __init__(self, path=STATUS, elapsed=0, observation="O1", work=ROOT):
        self.path = path
        self.work = work
        self.started = time.time()-elapsed
        self.last = 0
        self.eval_seconds = 0.
        self.samples = []
        runs = REWARD_RUNS if path==REWARD_STATUS else settings_for(observation)["runs"]
        if path==LOSS_STATUS:
            runs=LOSS_RUNS
        if path==GAMMA_STATUS:
            runs=GAMMA_RUNS
        if path==Path("outputs/phase25/progress.json"):
            from phase25 import RUNS as temporal_runs
            runs=temporal_runs
        if path==Path("outputs/phase26/progress.json"):
            from phase26 import RUNS as lr_runs
            runs=lr_runs
        self.data = dict(states={k:"待機中" for k in runs}, total=0, step=0, run="",
                         observation=observation, phase="2.1" if observation=="O2" else "2.0",
                         task="準備中", pid=os.getpid(), state="実行中")
        if path==REWARD_STATUS:
            self.data.update(phase="2.2",reward="R1")
        if path==LOSS_STATUS:
            self.data.update(phase="2.3",reward="R0",loss_id="L0",**{"loss_name":"smooth_l1_loss","beta":1.})
        if path==GAMMA_STATUS:
            self.data.update(phase="2.4",reward="R0",loss_id="L0",gamma=None)
        if path==Path("outputs/phase25/progress.json"):
            self.data.update(phase="2.5",reward="R0",loss_id="L0",gamma=DEFAULT_GAMMA)
        if path==Path("outputs/phase26/progress.json"):
            self.data.update(phase="2.6",reward="R0",loss_id="L0",gamma=DEFAULT_GAMMA)
        psutil.cpu_percent()

    def write(self, force=False, **kw):
        now = time.time()
        self.data.update(kw)
        if not force and now-self.last < 1:
            return
        self.last = now
        sample = resources()
        self.samples.append(sample)
        self.data.update(**sample, updated=now, elapsed=now-self.started)
        save(self.path, self.data)
        if self.data["state"] == "実行中":
            disk_check(self.work)


def usage(samples):
    return dict(cpu_mean=mean(s["cpu"] for s in samples), rss_peak=max(s["rss"] for s in samples),
                free_min=min(s["available"] for s in samples), disk_min=min(s["disk"] for s in samples))
