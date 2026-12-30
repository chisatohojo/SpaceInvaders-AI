"""Use only the first stage. Keep the archived cohort apart from new seeds."""
import csv
from statistics import mean
from phase20.analysis import table
from phase20.common import read,save
from . import RESULT,ALPHA,LIMIT


def describe(rows):
    total=lambda k:sum(g[k] for g in rows)
    n=total("n")
    avg=lambda k:mean(g[k] for g in rows if g[k] is not None)
    d=dict(games=len(rows),frames=round(total("seconds")*60),decisions=n,
           **{key:total(key) for key in ("depleted","ground","terminal_hit","lost","hit_candidates","near",
                                         "edge","modal","launches","hits","left","right","fire")},
           **{key:avg(key) for key in ("seconds","elapsed","drop","depth","wall_bits","lives","x","longest",
                                       "gap","adv_sd","v","formation_x")},
           **{f"lives{i}":sum(r["lives"]==i for r in rows) for i in range(4)})
    d["time_by_enemy"]={i:round(total(f"frames{i}")/60,3) for i in range(6,0,-1)}
    return d


def main():
    games=read(RESULT/"endgame.json")
    groups={"phase29":[g for g in games if g["source"]=="phase29"]}
    for code in ALPHA:
        groups[code]=[g for g in games if g["source"]=="independent" and g["kind"]=="L"
                      and g["step"]==LIMIT and g["run"][3:5]==code]
    early=groups["phase29"]
    assert len(early)==62 and sum(g["clear"] for g in early)==2
    groups["all_final"]=sum((groups[c] for c in ALPHA),[])
    out=[]
    for k,rows in groups.items():
        for flag in (0,1):
            sub=[g for g in rows if g["clear"]==flag]
            if sub:
                out.append(dict(group=k,clear=flag,**describe(sub)))
    save(RESULT/"outcomes.json",out)
    with (RESULT/"remaining.csv").open(encoding="utf8") as f:
        parts=list(csv.DictReader(f))
    data=[]
    for k in groups:
        keys={(r["source"],r["run"],r["kind"],r["step"],r["seed"]) for r in groups[k]}
        sub=[r for r in parts if (r["source"],r["run"],r["kind"],int(r["step"]),int(r["seed"])) in keys]
        for i in range(6,0,-1):
            for flag in ("0","1","all"):
                rr=[r for r in sub if int(r["remaining"])==i and flag in (r["clear"],"all")]
                if rr:
                    data.append(dict(group=k,remaining=i,clear=flag,games=len(rr),
                         **{m:sum(int(x[m]) for x in rr) for m in ("frames","launches","hits","edge","near","modal","n")}))
    table("outcome_by_remaining",data,RESULT)


if __name__=="__main__":
    main()
