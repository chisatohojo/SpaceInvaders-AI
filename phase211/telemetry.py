from statistics import mean
import csv
from . import RESULT,WORK,RUNS
from phase20.common import save,read


def summarize(path,run=None):
    with path.open(encoding="utf8") as f:
        items=[r for r in csv.DictReader(f) if (not run or r["run"]==run) and int(r["step"])>10000]
    return {k:round(mean(float(r[k]) for r in items if r[k]),4) for k in items[0]
            if k not in ("run","step","time") and any(r[k] for r in items)}


if __name__=="__main__":
    save(RESULT/"system.json",{r:summarize(WORK/"resources.csv",r) for r in RUNS})
