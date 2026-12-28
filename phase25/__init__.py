"""2 x 2 RAM-history and n-step study. Baseline lives in Phase 2.3."""
from pathlib import Path
from phase20.common import EXPERIMENT, LOSS_SETTINGS, LOSSES

CONDITIONS={"T0-N0":(1,1),"T0-N1":(1,3),"T1-N0":(4,1),"T1-N1":(4,3)}
ALL={f"{c}-S{i}":10000000+i*1000000 for c in CONDITIONS for i in (1,2,3)}
RUNS={k:v for k,v in ALL.items() if not k.startswith("T0-N0")}
INDEPENDENT={"S":range(45100000,45100100),"L":range(45200000,45200100)}
STATUS=Path("outputs/phase25/progress.json")
WORK=STATUS.parent
RESULT=Path("research/phase25")
if EXPERIMENT:
    WORK=WORK/"experiments"/EXPERIMENT
    RESULT=WORK/"results"
SETTINGS=dict(LOSS_SETTINGS,runs=RUNS,**LOSSES["L0"],loss_id="L0",
              conditions={k:list(v) for k,v in CONDITIONS.items()},
              baseline="research/phase23/D1-L0-S{1,2,3}",
              independent={k:[r.start,r.stop-1] for k,r in INDEPENDENT.items()},
              parameters={"T0":33798,"T1":82950},layers={"T0":[128,128,128,6],"T1":[512,128,128,6]},
              storage="uint8",unit="environment decisions",pending_at_limit="exclude from replay")


def folder(run,local=False):
    if run.startswith("T0-N0"):
        return Path("outputs" if local else "research")/"phase23"/run.replace("T0-N0","D1-L0")
    return (WORK if local else RESULT)/run


def condition(run):
    return run.rsplit("-",1)[0]


def discount(run):
    return SETTINGS["gamma"]


def config(length,horizon):
    if (length,horizon) not in CONDITIONS.values():
        raise ValueError("Unknown temporal settings")
    return dict(SETTINGS,history_length=length,n_step=horizon,layers=[128*length,128,128,6],
                parameters=33798+16384*(length-1))
