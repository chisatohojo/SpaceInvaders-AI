"""Phase 2.8. Only the online and target architecture changes."""
from pathlib import Path
from phase27 import MARKS,MILLIONS,LIMIT,CONFIG as PREV,RUNS as OLD,RESULT as BASE,digest

RESULT=Path("research/phase28")
WORK=Path("outputs/phase28")
STATUS=WORK/"progress.json"
RUNS={f"M1-{r[-2:]}":s for r,s in OLD.items()}
ALL={**{r.replace("M1","M0"):s for r,s in RUNS.items()},**RUNS}
INDEPENDENT={"S":range(48100000,48100100),"L":range(48200000,48200100)}
CONFIG=dict(PREV,architecture="M1",layers=dict(shared=[512,128],value=[128,64,1],advantage=[128,64,6]),
            aggregation="V + A - mean(A, dim=-1)",parameters=82631,baseline="phase27 LR1",
            source_commit="8b116347564ba2e1883438b7fa056c2fba50b95f",
            runs=RUNS,evaluation_runs=ALL,independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()})


def folder(run):
    return BASE/("T1-N1-LR1-"+run[-2:]) if run.startswith("M0") else RESULT/run


def model(run,step):
    return folder(run)/f"{step:07d}.npz"
