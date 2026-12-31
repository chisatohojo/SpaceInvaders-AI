"""Fixed policies, paired resampling at the game-seed level across training replicas."""
import numpy as np
from phase20.common import read,save
from phase20.analysis import table
from . import ALL,TARGET,RESULT,LIMIT
from .plus import wilson


def main():
    rows=[]
    rng=np.random.default_rng(212)
    for ds in ("formal","independent"):
        for k in "SL":
            n=30 if ds=="formal" and k=="L" else 100
            idx=rng.integers(n,size=(5000,n))
            ref={}
            for code in TARGET:
                data={}
                for r in ALL:
                    if r[3:5]==code:
                        best=read(RESULT/r/"selection.json")["best"]
                        games=read(RESULT/r/"games.json")
                        for role in ("Final","Best"):
                            part=[g for g in games if g["dataset"]==ds and g["kind"]==k and
                                g["step"]==(LIMIT if role=="Final" else best)]
                            assert len(part)==n
                            data.setdefault(role,[]).append(part)
                for role,parts in data.items():
                    seeds=[g["seed"] for g in parts[0]]
                    assert all([g["seed"] for g in part]==seeds for part in parts)
                    for name,f in (("score",lambda x:x["score"]),("first",lambda x:int(x["clears"]>0)),
                                   ("second",lambda x:int(x["clears"]>1)),("perfect",lambda x:x["perfect_first"])):
                        a=np.array([[f(g) for g in part] for part in parts])
                        means=a.mean(1)
                        boot=a.mean(0)[idx].mean(1)
                        center=float(a.mean())
                        if code=="E0":
                            ref[role,name]=seeds,center,boot
                        games0,value0,boot0=ref[role,name]
                        assert games0==seeds
                        low,high=np.percentile(boot,[2.5,97.5]).tolist() if np.ptp(a)>0 else (None,None)
                        lo,hi=np.percentile(boot-boot0,[2.5,97.5]).tolist() if np.ptp(boot-boot0)>0 else (None,None)
                        rows.append(dict(dataset=ds,kind=k,role=role,method=code,metric=name,n=a.size,
                            total=int(a.sum()),estimate=center,model_sd=float(means.std()),low=low,high=high,
                            diff=center-value0,diff_low=lo,diff_high=hi))
    table("intervals",rows,RESULT)
    save(RESULT/"intervals.json",rows)


if __name__=="__main__":
    main()
