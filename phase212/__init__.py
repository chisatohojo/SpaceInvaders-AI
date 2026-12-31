"""Single replay ring. Change the training distribution, not the policy or reward."""
from pathlib import Path
from phase211 import folder as prior_folder
from phase29 import MARKS,MILLIONS,LIMIT,CONFIG as PREV,RUNS as OLD,digest

RESULT=Path("research/phase212")
WORK=Path("outputs/phase212")
STATUS=WORK/"progress.json"
FACTORS={"E3":2,"E4":4}
TARGET={"E0":None,"E1":.1,"E2":.2,"E3":.1,"E4":.1,"P1":None}
ALL={r.replace("P1",k):s for k in TARGET for r,s in OLD.items()}
RUNS={r:s for r,s in ALL.items() if r[3:5] in FACTORS}
INDEPENDENT={"S":range(52100000,52100100),"L":range(52200000,52200100)}
PLUS=range(52300000,52301000)
CONFIG=dict(PREV,baseline="phase28 M1 Uniform (E0), phase211 fixed E1/E2, phase29 M1-P1 reference",
            source_commit="2d33fb42d4ebd253997b03e7b536d4a73a93e919",
            runs=RUNS,evaluation_runs=ALL,independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()},
            plus=[PLUS.start,PLUS.stop-1],targets=TARGET,factors=FACTORS,adaptive="max(r,min(multiplier*r,.10)), stochastic rounding",strata="latest byte 17 at start, 1..6, all stages",
            replay_rng="default_rng([seed,211])",sampler="unique late, replacement ordinary, shuffle",
            fallback="global with replacement at zero or >= target",importance_weights=False)
CONFIG.pop("per")


def config(code):
    if code not in FACTORS:
        raise ValueError("Expected E3/E4")
    return dict(CONFIG,multiplier=FACTORS[code],replay_id=code,late_target=TARGET[code])


def folder(run):
    return RESULT/run if run in RUNS else prior_folder(run)


def model(run,step):
    return folder(run)/f"{step:07d}.npz"
