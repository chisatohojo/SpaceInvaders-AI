"""PER is the only training intervention relative to Phase 2.8."""
from pathlib import Path
from phase28 import MARKS,MILLIONS,LIMIT,CONFIG as PREV,RUNS as OLD,digest,folder as old_folder

RESULT=Path("research/phase29")
WORK=Path("outputs/phase29")
STATUS=WORK/"progress.json"
RUNS={f"M1-P1-{r[-2:]}":s for r,s in OLD.items()}
ALL={**{f"M{m}-P0-{r[-2:]}":s for m in range(2) for r,s in OLD.items()},**RUNS}
INDEPENDENT={"S":range(49100000,49100100),"L":range(49200000,49200100)}
PER=dict(alpha=.6,beta_start=.4,beta_end=1.,epsilon=1e-6,duplicates="max abs TD",initial=1.,
         beta_clock=[10000,LIMIT],sampler="iid with replacement",rng="SeedSequence([seed,29])")
CONFIG=dict(PREV,per=PER,baseline="phase28 M1-P0, phase27 M0-P0",
            source_commit="12f6f990046e87e33cb1730c3159528911cc2684",
            runs=RUNS,evaluation_runs=ALL,independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()})


def folder(run):
    return RESULT/run if run in RUNS else old_folder(run.replace("-P0",""))


def model(run,step):
    return folder(run)/f"{step:07d}.npz"
