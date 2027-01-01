"""Phase 2.13: life loss only. R0 uses the original M1 artifacts."""
from pathlib import Path
from phase28 import CONFIG as BASE, MARKS, MILLIONS, LIMIT, RUNS as PRIOR, RESULT as OLD, digest

WORK=Path("outputs/phase213")
RESULT=Path("research/phase213")
COST={"R0":0,"R2-25":25,"R2-50":50}
ALL={f"{key}-{r[-2:]}":seed for key in COST for r,seed in PRIOR.items()}
RUNS={r:s for r,s in ALL.items() if not r.startswith("R0-")}
INDEPENDENT={"S":range(53100000,53100100),"L":range(53200000,53200100)}
PLUS=range(53300000,53301000)


def condition(run):
    return run.rsplit("-S",1)[0]


def cost(run):
    return COST[condition(run)]


def reward(run):
    return "R2" if cost(run) else "R0"


def folder(run):
    return RESULT/run if cost(run) else OLD/("M1-"+run[-2:])


def model(run,step):
    return folder(run)/f"{step:07d}.npz"


CONFIG=dict(BASE,source_commit="ee339c40732acec298c8909a256c8186459c12b2",baseline="phase28 M1",
            runs=RUNS,order=list(RUNS),evaluation_runs=ALL,phase="2.13",prior_steps=180000000,
            reward={r:reward(r) for r in ALL},life_penalty=COST,uniform_replacement=True,
            formula="raw - c * max(0, lives_before - lives_after), before 3-step",pilot_seed=18009913,
            independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()},plus=[PLUS.start,PLUS.stop-1],
            evaluation=dict(epsilon=0,selection="highest mean raw validation score, earliest tie",
            steps=list(MILLIONS)+["Best"],plus=["Final","Best"],S=[1700,1],L=[15000,0],
            follow="all S+ clears from reset, L protocol; exact prefix, separate denominator",
            primary=["Best S+ clear1","Best independent L mean score"],thresholds=[18,30,33,35,36],
            tracking=[54,66,69,71],bootstrap=dict(seed=213013,Splus=2000,L=5000,paired="game seed")))
