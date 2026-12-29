from phase20.common import read
from . import RESULT,RUNS
from .replay import CATEGORIES,EDGES


def summarize():
    composition,per,dist=[],[],[]
    for run in RUNS:
        blocks=read(RESULT/run/"per.json")
        reused=0
        for b in blocks:
            key=dict(run=run,step=b["step"])
            draws=b["draws"]
            assert sum(b["weight_hist"])==draws and sum(b["priority_hist"])==b["valid"]
            reused+=sum(i*n for i,n in enumerate(b["reuse_evicted"]))
            per.append(dict(run=run,**{k:v for k,v in b.items() if not isinstance(v,list)},
                            duplicate_rate=b["duplicates"]/draws,old_rate=b["old"]/draws))
            for i,k in enumerate(CATEGORIES):
                a=b["inserted"][i]/b["registered"]
                c=b["resident"][i]/b["valid"]
                d=b["sampled"][i]/draws
                composition.append(dict(**key,category=k,insertions=b["inserted"][i],resident=b["resident"][i],
                    sampled=b["sampled"][i],registered_share=a,resident_share=c,sample_share=d,
                    ratio=d/a if a else None))
            for k in ("priority_hist","weight_hist","reuse_evicted","reuse_live"):
                for i,n in enumerate(b[k]):
                    if n:
                        dist.append(dict(**key,metric=k,lower=EDGES[i] if k.endswith("hist") else i,count=n))
    return dict(composition=composition,per=per,per_distribution=dist)
