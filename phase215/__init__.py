"""Paired seed replication, Phase 2.15."""
from pathlib import Path
from phase214 import CONFIG as BASE,RESULT as PREVIOUS,OLD,MARKS,MILLIONS,LIMIT,REACH,spec,condition,digest

WORK=Path("outputs/phase215")
RESULT=Path("research/phase215")
METHODS=("O1","O4-X")
GROUPS=dict(A=(1,2,3),B=(4,5,6),C=(1,2,3,4,5,6))
SEEDS={i:10000000+1000000*i for i in GROUPS["C"]}
ALL={f"{m}-S{i}":s for m in METHODS for i,s in SEEDS.items()}
RUNS={r:ALL[r] for r in ("O1-S4","O4-X-S4","O4-X-S5","O1-S5","O1-S6","O4-X-S6")}
FOLDERS={r:(RESULT/r if r in RUNS else OLD/("M1-"+r[-2:]) if condition(r)=="O1" else PREVIOUS/r) for r in ALL}
TOTAL=LIMIT*len(RUNS)
MILESTONES=(10000000,20000000,30000000)
TRACK=(36,42,48,54,60,66,69,70,71,72,73,74,75,76,78,80,84,90,96,102,106,107,108)
PAIRS=((18,25),(18,30),(25,30),(30,33),(30,35),(30,36),(33,34),(34,35),(35,36))
INDEPENDENT={"S":range(55100000,55100100),"L":range(55200000,55200100)}
PLUS=range(55300000,55301000)
PILOT=18400000
TEST=18600000
EVAL=dict(BASE["evaluation"])
EVAL.pop("ablation")
EVAL.update(secondary=["Final independent L mean score","Final S+ clear1"],tracking=list(TRACK),
    paired="O4-X minus O1",bootstrap=dict(Splus=2000,L=5000,training=10000,seed=215015),
    groups={k:list(v) for k,v in GROUPS.items()},primary_cohort="B",allocated=60480)
CONFIG=dict(BASE,phase="2.15",source_commit="775ddab237c47c98398aa85cf3f5d60b6b4cb4d8",
    prior_steps=240000000,order=list(RUNS),runs=RUNS,evaluation_runs=ALL,
    baseline="phase28 M1 and phase214 O4-X",folders={r:p.as_posix() for r,p in FOLDERS.items()},
    input={m:spec(m) for m in METHODS},parameters={m:spec(m)["parameters"] for m in METHODS},
    layers={m:dict(BASE["layers"],shared=[spec(m)["width"],128]) for m in METHODS},
    independent={k:[s.start,s.stop-1] for k,s in INDEPENDENT.items()},plus=[PLUS.start,PLUS.stop-1],
    pilot_seed=PILOT,evaluation=EVAL,training_seed_block=100000)


def folder(run):
    return FOLDERS[run]


def model(run,step):
    return folder(run)/f"{step:07d}.npz"
