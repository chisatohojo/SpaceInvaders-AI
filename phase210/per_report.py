"""Report observed draws separately from full-buffer probabilities."""
import numpy as np
from phase20.common import read,save
from phase20.analysis import table
from phase20.plot import graph
from phase27.analysis import TICKS
from . import ALL,RUNS,RESULT,ALPHA,folder


def aggregate():
    from .analysis import SERIES
    from phase29.replay import CATEGORIES,EDGES
    metrics,composition,hist,curve=[],[],[],[]
    for arch in SERIES:
        if arch.endswith("P0"):
            continue
        items={run:read(folder(run)/"per.json") for run in ALL if run.startswith(arch)}
        for run,blocks in [*items.items(),("all",sum(items.values(),[]))]:
            info=dict(architecture=arch,run=run,alpha=ALPHA[arch[3:]])
            total=lambda k:sum(x[k] for x in blocks)
            draws=total("draws")
            avg=lambda k:sum(x[k]*x["draws"] for x in blocks)/draws if k in blocks[0] else None
            retired=np.sum([x["reuse_evicted"] for x in blocks],axis=0)
            metrics.append(dict(**info,draws=draws,registered=total("registered"),priority_mean=total("priority_mean")/len(blocks),
                mean_of_medians=total("priority_median")/len(blocks),priority_max=max(x["priority_max"] for x in blocks),
                dup=total("duplicates")/draws,age=avg("age"),old=total("old")/draws,ess=avg("ess"),
                is_mean=avg("is_mean"),sample_p=avg("sample_p"),top_one=avg("top_one"),hhi=avg("hhi"),
                uses=draws/total("registered"),evicted=int(retired.sum()),unused=int(retired[0]),
                unused_rate=float(retired[0]/retired.sum()),over100=int(retired[-1]),
                median_reuse=int(np.searchsorted(retired.cumsum(),retired.sum()/2))))
            for i,k in enumerate(CATEGORIES):
                n,m,h=[sum(x[name][i] for x in blocks) for name in ("inserted","resident","sampled")]
                a,b,c=n/total("registered"),m/total("valid"),h/draws
                mass=sum(x["weighted"][i] for x in blocks)/total("weight_sum") if "weighted" in blocks[0] else None
                composition.append(dict(**info,category=k,n=n,m=m,h=h,registration=a,resident=b,sampled=c,
                    ratio=c/a if a else None,over_stock=c/b if b else None,uses=h/n if n else None,
                    weight_share=mass,weight_over_stock=mass/b if b and mass is not None else None))
            for k in ("priority_hist","sampled_hist","weight_hist","reuse_evicted","reuse_live"):
                if k not in blocks[0]:
                    continue
                counts=np.sum([x[k] for x in blocks],axis=0) if k!="reuse_live" else np.sum(
                    [x[k] for x in blocks if x["step"]==5000000],axis=0)
                if k in ("sampled_hist","weight_hist"):
                    assert counts.sum()==draws
                for i,n in enumerate(counts.tolist()):
                    hist.append(dict(**info,metric=k,lower=EDGES[i] if k.endswith("hist") else i,count=n))
        for block in zip(*items.values(),strict=True):
            curve.append(dict(run=arch,step=block[0]["step"],
                **{k:sum(x[k] for x in block)/3 for k in ("ess","is_mean","sample_p")},
                late=sum(x["sampled"][2] for x in block)/sum(x["draws"] for x in block),
                high=sum(x["sampled"][4] for x in block)/sum(x["draws"] for x in block)))
    table("per_totals",metrics,RESULT)
    table("per_categories",composition,RESULT)
    table("per_distribution",hist,RESULT)
    save(RESULT/"per_summary.json",dict(metrics=metrics,composition=composition,edges=EDGES))
    graph(RESULT/"sampling.svg",curve,"優先抽出の推移　10万手区間の3ラン平均",
          [("ess","実効サンプルサイズ（32件中）",False),("is_mean","平均 IS 重み",False),
           ("late","残敵6体以下の抽出割合",True),("high","50点以上の得点を含む抽出割合",True)],
          {k:v for k,v in SERIES.items() if k!="M1-P0"},TICKS)


def frozen():
    """Final checkpoint only. No learner updates, including on legacy P1."""
    import torch
    from phase29 import WORK as OLD
    from phase29.replay import CATEGORIES,EDGES,BITS
    from .learner import concentration
    from . import WORK
    rows=[]
    for run in ALL:
        if "-P0-" in run:
            continue
        path=(WORK if run in RUNS else OLD)/(run+".pt")
        snap=torch.load(path,map_location="cpu",weights_only=False)["agent"]
        b=snap["buffer"]
        p=b.tree.p**b.tree.alpha
        assert len(p)==100000 and b.tree.alpha==ALPHA[run[3:5]] and snap["per_beta"]==1
        prob=p/p.sum()
        tags=(b.tags[:,None]&BITS)>0
        rows.append(dict(run=run,**concentration(p),by_category=dict(zip(CATEGORIES,(prob@tags).tolist())),
                    weighted_at_beta1=dict(zip(CATEGORIES,tags.mean(0).tolist())),
                    expected_hist=np.histogram(b.tree.p,EDGES,weights=prob)[0].tolist()))
        del snap,b
    save(RESULT/"frozen_tree.json",rows)


if __name__=="__main__":
    aggregate()
    frozen()
