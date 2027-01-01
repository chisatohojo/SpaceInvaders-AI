"""Phase 2.14. Uniform replay, a shared untrained base and two representations."""
from pathlib import Path
from phase28 import CONFIG as BASE, MARKS,MILLIONS,LIMIT,RUNS as PRIOR,RESULT as OLD,digest

WORK=Path("outputs/phase214")
RESULT=Path("research/phase214")
METHODS=("O1","O4-B","O4-X")
ALL={f"{key}-{r[-2:]}":s for key in METHODS for r,s in PRIOR.items()}
RUNS={r:s for r,s in ALL.items() if not r.startswith("O1-")}
INDEPENDENT={"S":range(54100000,54100100),"L":range(54200000,54200100)}
PLUS=range(54300000,54301000)
TRACK=(42,48,54,60,66,69,70,71)
REACH=(1,5,10,15,18,20,25,27,30,33,34,35,36)
PAIRS=((18,30),(25,30),(30,33),(30,35),(30,36),(33,36),(35,36))


def condition(run):
    return run.rsplit("-S",1)[0]


def folder(run):
    return RESULT/run if run in RUNS else OLD/("M1-"+run[-2:])


def model(run,step):
    return folder(run)/f"{step:07d}.npz"


def spec(method):
    return dict(observation=method,feature={"O1":"none","O4-B":"low6_lsb_first_x255",
        "O4-X":"live_x_sorted_zero_padded_int16"}[method],width=512 if method=="O1" else 656,
        order="RAM4" if method=="O1" else "RAM4_then_extra4_oldest_first",normalization="uint8/255",
        history_length=4,n_step=3,reward="R0",gamma=.99,architecture="M1",lr=.00005,
        parameters=82631 if method=="O1" else 101063)


CONFIG=dict(BASE,source_commit="e17b0a43e024eddbf95ee1844d8e091611823bbe",baseline="phase28 M1",
            runs=RUNS,order=list(RUNS),evaluation_runs=ALL,phase="2.14",prior_steps=210000000,
            uniform_replacement=True,input={m:spec(m) for m in METHODS},pilot_seed=18009914,
            layers=dict(BASE["layers"],shared=[656,128]),parameters=101063,
            initialization="fresh M1(seed); zero-pad shared columns 512:656",
            independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()},plus=[PLUS.start,PLUS.stop-1],
            evaluation=dict(epsilon=0,selection="highest mean raw validation score, earliest tie",
            steps=list(MILLIONS)+["Best"],plus=["Final","Best"],S=[1700,1],L=[15000,0],
            follow="all S+ clears from reset, exact prefix, L",ablation="additional columns zero independent L Best+Final",
            primary=["Best S+ clear1","Best independent L mean score"],thresholds=list(REACH),
            tracking=list(TRACK),bootstrap=dict(seed=214014,Splus=2000,L=5000,paired="game seed")))
