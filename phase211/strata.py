"""Exact lifetime counts, including right-censored entries still in the ring."""
from collections import Counter
from math import ceil
from phase20.common import read,save
from phase20.analysis import table
from . import RUNS,RESULT


def ratio(a,b):
    return a/b if b else None


def details(hist):
    n=sum(hist.values())
    total=sum(k*v for k,v in hist.items())
    def rank(i):
        for x in sorted(hist):
            i-=hist[x]
            if i<=0:
                return x
    top=ceil(n*.01)
    draws=0
    for x in sorted(hist,reverse=True):
        used=min(hist[x],top)
        draws+=x*used
        top-=used
        if not top:
            break
    return dict(reuse=ratio(total,n),p50=(rank((n+1)//2)+rank(n//2+1))/2 if n else None,
        p99=rank(ceil(.99*n)),maximum=max(hist,default=None),top1_share=ratio(draws,total),
        hhi=ratio(sum(k*k*v for k,v in hist.items()),total**2))


def aggregate():
    out=[]
    curves=[]
    audits=[]
    for run in RUNS:
        report=read(RESULT/run/"strata.json")
        blocks=report["blocks"]
        prev=Counter()
        retired=[Counter() for _ in range(14)]
        for b in blocks:
            for i,k,n in b["evicted"]:
                retired[i][k]+=n
            data=Counter({k:sum(v for i,v in enumerate(b[k]) if i%7)
                          for k in ("registered","sampled","exposure")})
            data.update({k:b[k] for k in ("batches","short","missing","requested","duplicate")})
            d=data-prev
            curves.append(dict(run=run,step=b["step"],stock=b["stock"],new=d["registered"],
                draws=d["sampled"],share=d["sampled"]/(32*d["batches"]),exposure=d["exposure"]/d["batches"],
                shortage=d["short"]/d["batches"],fill=ratio(d["missing"],d["requested"]),
                duplicates=d["duplicate"]/(32*d["batches"])))
            prev=data
        hist=[c.copy() for c in retired]
        for i,k,n in report["active"]:
            hist[i][k]+=n
        b=blocks[-1]
        for i,c in enumerate(hist):
            assert sum(c.values())==b["registered"][i]
            assert sum(k*v for k,v in c.items())==b["sampled"][i]
            assert b["inventory"][i]+sum(retired[i].values())==b["registered"][i]
        audits.append(dict(run=run,**{k:b[k] for k in ("late_target","observed","lift","shortage","batches",
            "empty","limited","natural","requested","missing","duplicate","late_duplicate")},
            fill=ratio(b["missing"],b["requested"]),duplicate_rate=b["duplicate"]/(32*b["batches"]),
            label_s=report["label_seconds"],draw_s=report["draw_seconds"]))
        for stage in ("all","1","2+"):
            for mode in ("ordinary","late",*map(str,range(6,0,-1))):
                ids=[i for i in range(14) if (stage=="all" or (stage=="1")== (i<7)) and
                     (i%7!=0 if mode=="late" else i%7==0 if mode=="ordinary" else i%7==int(mode))]
                def count(key):
                    return sum(b[key][i] for i in ids)
                def fraction(key):
                    return ratio(count(key),sum(b[key]))
                dead=sum((retired[i] for i in ids),Counter())
                retired_n=sum(dead.values())
                reg=fraction("registered")
                s=fraction("sampled")
                exp=count("exposure")/b["batches"]
                out.append(dict(run=run,stage=stage,group=mode,registered=count("registered"),inventory=count("inventory"),
                    sampled=count("sampled"),registration=reg,stock=fraction("inventory"),exposure=exp,share=s,
                    vs_registered=ratio(s,reg),vs_exposure=ratio(s,exp),evicted=retired_n,unused=dead[0],
                    unused_rate=ratio(dead[0],retired_n),**details(sum((hist[i] for i in ids),Counter()))))
    for name,rows in [("strata",out),("sampling",audits),("strata_curve",curves)]:
        table(name,rows,RESULT)
        save(RESULT/(name+".json"),rows)
    from phase20.plot import graph
    from phase27.analysis import TICKS
    from .analysis import SERIES
    from statistics import mean
    series={k:v for k,v in SERIES.items() if k[3]=="E" and k[-1]!="0"}
    means=[]
    for k in series:
        for step in range(100000,5000001,100000):
            group=[r for r in curves if r["step"]==step and r["run"].startswith(k)]
            means.append(dict(run=k,step=step,**{v:mean(r[v] for r in group) for v in ("share","exposure","shortage")}))
    graph(RESULT/"strata.svg",means,"終盤経験の利用状況　10万手区間・3ラン平均",
        [("exposure","更新時の平均在庫比率",True),("share","抽出割合",True),("shortage","不足バッチ率",True)],series,TICKS)
