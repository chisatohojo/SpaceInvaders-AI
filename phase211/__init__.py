"""Single replay ring. Change the training distribution, not the policy or reward."""
from pathlib import Path
from phase29 import MARKS,MILLIONS,LIMIT,CONFIG as PREV,RUNS as OLD,digest,folder as old_folder

RESULT=Path("research/phase211")
WORK=Path("outputs/phase211")
STATUS=WORK/"progress.json"
TARGET={"E0":None,"E1":.1,"E2":.2,"P1":None}
ALL={r.replace("P1",k):s for k in TARGET for r,s in OLD.items()}
RUNS={r:s for r,s in ALL.items() if TARGET[r[3:5]]}
INDEPENDENT={"S":range(51100000,51100100),"L":range(51200000,51200100)}
PLUS=range(51300000,51301000)
CONFIG=dict(PREV,baseline="phase28 M1 Uniform (E0), phase29 M1-P1 reference",
            source_commit="5d62664fdacee247d3d9592515830e5253a6b4b3",
            runs=RUNS,evaluation_runs=ALL,independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()},
            plus=[PLUS.start,PLUS.stop-1],targets=TARGET,strata="latest byte 17 at start, 1..6, all stages",
            replay_rng="default_rng([seed,211])",sampler="unique late, replacement ordinary, shuffle",
            fallback="global with replacement at zero or >= target",importance_weights=False)
CONFIG.pop("per")


def config(code):
    if not TARGET[code]:
        raise ValueError("Expected E1/E2")
    return dict(CONFIG,replay_id=code,late_target=TARGET[code])


def folder(run):
    return RESULT/run if run in RUNS else old_folder(run.replace("-E0-","-P0-"))


def model(run,step):
    return folder(run)/f"{step:07d}.npz"
