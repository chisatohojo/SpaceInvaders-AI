"""Compute ratios from counts, never by averaging sparse per-block ratios."""
from phase20.common import read,save
from phase20.plot import graph
from phase20.analysis import table
from phase27.analysis import TICKS
from . import RUNS,RESULT
from .replay import CATEGORIES,EDGES


def aggregate():
    blocks={r:read(RESULT/r/"per.json") for r in RUNS}
    rows=[]
    metrics=[]
    for run,data in [*blocks.items(),("all",sum(blocks.values(),[]))]:
        total=lambda k:sum(x[k] for x in data)
        draws=total("draws")
        avg=lambda k:sum(x[k]*x["draws"] for x in data)/draws
        retired=list(map(sum,zip(*(x["reuse_evicted"] for x in data))))
        metrics.append(dict(run=run,draws=draws,registered=total("registered"),
            valid_snapshots=total("valid"),priority_mean=total("priority_mean")/len(data),
            mean_of_medians=total("priority_median")/len(data),priority_max=max(x["priority_max"] for x in data),
            dup=total("duplicates")/draws,age=avg("age"),old=total("old")/draws,
            ess=avg("ess"),is_mean=avg("is_mean"),sample_p=avg("sample_p"),
            evicted=sum(retired),unused=retired[0],over100=retired[-1],
            median_reuse=next(i for i in range(len(retired)) if sum(retired[:i+1])>=sum(retired)/2)))
        for i,k in enumerate(CATEGORIES):
            n,m,h=[sum(x[name][i] for x in data) for name in ("inserted","resident","sampled")]
            a,b,c=n/total("registered"),m/total("valid"),h/draws
            rows.append(dict(run=run,category=k,n=n,m=m,h=h,registration=a,resident=b,sampled=c,
                             ratio=c/a if a else None,uses=h/n if n else None))
    table("per_totals",metrics,RESULT)
    table("per_categories",rows,RESULT)
    save(RESULT/"per_summary.json",dict(metrics=metrics,composition=rows,edges=EDGES))
    series=dict(zip(RUNS,[("#486b8f","5 3"),("#048069",""),("#b65525","2 4")]))
    curve=[]
    for r,items in blocks.items():
        for x in items:
            curve.append(dict(run=r,**x,late=x["sampled"][2]/x["draws"],
                 fraction=x["sampled"][4]/x["draws"]))
    graph(RESULT/"sampling.svg",curve,"優先抽出の推移　10万手ごとの集計",
          [("ess","実効サンプルサイズ（32件中）",False),("is_mean","平均 IS 重み",False),
           ("late","残敵6体以下の抽出割合",True),("fraction","50点以上の得点を含む抽出割合",True)],
          series,TICKS)


if __name__=="__main__":
    aggregate()
