"""Phase 2.10. Only the priority exponent changes."""
from pathlib import Path
from phase29 import MARKS,MILLIONS,LIMIT,CONFIG as PREV,RUNS as OLD,digest,folder as old_folder,PER

RESULT=Path("research/phase210")
WORK=Path("outputs/phase210")
STATUS=WORK/"progress.json"
ALPHA={"P0":0.,"P2":.2,"P3":.4,"P1":.6}
ALL={r.replace("P1",k):s for k in ALPHA for r,s in OLD.items()}
RUNS={r:s for r,s in ALL.items() if r[3:5] in ("P2","P3")}
INDEPENDENT={"S":range(50100000,50100100),"L":range(50200000,50200100)}
CONFIG=dict(PREV,baseline="phase28 M1-P0, phase29 M1-P1",per={k:dict(PER,alpha=v) for k,v in ALPHA.items() if k!="P0"},
            source_commit="2ca8aa845d2e2eaa78154b7e5d52d5c5cdad1a19",
            runs=RUNS,evaluation_runs=ALL,independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()})


def config(code):
    return dict(CONFIG,per_id=code,per=CONFIG["per"][code])


def folder(run):
    return RESULT/run if run in RUNS else old_folder(run)


def model(run,step):
    return folder(run)/f"{step:07d}.npz"
