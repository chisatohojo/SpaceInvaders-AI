"""Fixed versus late cosine learning rates for temporal Double DQN."""
from math import cos,pi
from pathlib import Path
import phase25
from phase20.common import EXPERIMENT,STEPS

SCHEDULES={
    "LR0":dict(mode="fixed",initial=.0001,final=.0001),
    "LR1":dict(mode="fixed",initial=.00005,final=.00005),
    "LR2":dict(mode="cosine",initial=.0001,final=.00001,start=500000,end=STEPS)}
RUNS={f"T1-N1-{lr}-S{i}":phase25.RUNS[f"T1-N1-S{i}"] for lr in ("LR1","LR2") for i in (1,2,3)}
ALL={**{r.replace("T1-N1","T1-N1-LR0"):s for r,s in phase25.ALL.items()},**RUNS}
STATUS=Path("outputs/phase26/progress.json")
WORK=STATUS.parent
RESULT=Path("research/phase26")
if EXPERIMENT:
    WORK=WORK/"experiments"/EXPERIMENT
    RESULT=WORK/"results"
INDEPENDENT={"S":range(46100000,46100100),"L":range(46200000,46200100)}
SETTINGS=dict(phase25.config(4,3),runs=RUNS,lr=SCHEDULES,baseline="research/phase25/T1-N1-S{1,2,3}",
              conditions={"T1-N1":[4,3]},lr_unit="vector end, real decisions",sample_updates=250,
              independent={k:[r.start,r.stop-1] for k,r in INDEPENDENT.items()},
              evaluation_runs=ALL,selection="validation mean, earliest tie",roles=["Final","Best","BestNonzero"])


def label(run):
    return run.split("-")[-2] if "-LR" in run else phase25.condition(run)


def folder(run,local=False):
    if run in RUNS:
        return (WORK if local else RESULT)/run
    return phase25.folder(run.replace("-LR0",""),local)


def config(code):
    return dict(SETTINGS,lr_id=code,lr=SCHEDULES[code])


def rate(schedule,step):
    if schedule["mode"]=="fixed" or step<=schedule["start"]:
        return schedule["initial"]
    p=min(1.,(step-schedule["start"])/(schedule["end"]-schedule["start"]))
    return schedule["final"]+.5*(schedule["initial"]-schedule["final"])*(1+cos(pi*p))
