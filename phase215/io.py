import csv
from . import RESULT
from phase20.common import read,save


def table(name,rows):
    rows=list(rows)
    path=RESULT/(name+".csv")
    keys=dict.fromkeys(k for r in rows for k in r)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,keys,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load(name):
    with (RESULT/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)
