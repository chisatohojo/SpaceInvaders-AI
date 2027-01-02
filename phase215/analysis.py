"""All descriptive rates include numerators, denominators and Wilson intervals."""
from collections import Counter,defaultdict
from math import sqrt
from statistics import mean,median,pstdev,stdev
import numpy as np
from phase20.common import read,save
from phase214.detail import BINS
from . import RESULT,ALL,MARKS,REACH,TRACK,PAIRS,METHODS,GROUPS,LIMIT,condition,folder
from .evaluate import roles,games
from .io import table


def div(a,b):
    return a/b if b else None


def rate(k,n):
    if not n:
        return dict(num=k,den=n,rate=None,lo=None,hi=None)
    a=k/n
    z=1.959963984540054
    center=(a+z*z/(2*n))/(1+z*z/n)
    margin=z*sqrt(a*(1-a)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(num=k,den=n,rate=a,lo=max(0.,center-margin),hi=min(1.,center+margin))


def groups():
    for i in GROUPS["C"]:
        yield f"S{i}",(i,)
    yield from GROUPS.items()


def window(run,curve,lo,hi,best,updates,td):
    seq=[g for g in curve if lo<=g["step"]<=hi]
    score=np.array([g["score"] for g in seq])
    steps=np.array([g["step"] for g in seq])
    trough=int(np.argmax(np.maximum.accumulate(score)-score))
    peak=int(np.argmax(score[:trough+1]))
    drawdown=float(score[peak]-score[trough])
    recovery=int(np.argmax(score[trough:]))+trough
    avg=lambda key:mean(g[key] for g in seq)
    out=dict(run=run,start=lo,end=hi,n=len(seq),auc=float(np.trapezoid(score,steps)/(hi-lo)),
        score=avg("score"),kills=avg("kills"),seconds=avg("seconds"),sd=pstdev(float(x) for x in score),
        maximum=float(score.max()),minimum=float(score.min()),change=float(score[-1]-score[0]),
        drawdown=drawdown,peak_at=int(steps[peak]),trough_at=int(steps[trough]),
        recovery_after=float(score[recovery]-score[trough]),recovery_at=int(steps[recovery]),
        rise=float((score-np.minimum.accumulate(score)).max()),best_at=best,remaining=LIMIT-best,
        best_minus_final=max(g["score"] for g in curve)-curve[-1]["score"])
    for src in (updates,td):
        part=[x for x in src if lo<x["step"]<=hi]
        for k in part[0]:
            if k in ("step","update","updates","beta","lr","loss_id","loss_name") or not isinstance(part[0][k],(int,float)):
                continue
            out[k]=mean(x[k] for x in part)
        if src is td:
            out["mae"]=mean(x["all"]["mae"] for x in part)
            out["linear_rate"]=mean(x["all"]["linear_rate"] for x in part)
    return out


def curves(best):
    seqs=[]
    stability=[]
    for r in ALL:
        vals=list(games(r,"validation"))
        seq=[]
        for s in MARKS:
            part=[g for g in vals if g["step"]==s]
            assert len(part)==20
            seq.append(dict(run=r,step=s,**{k:mean(g[k] for g in part) for k in ("score","kills","seconds","q","mc")}))
        save(RESULT/r/"curve.json",seq)
        seqs.extend(seq)
        updates=read(folder(r)/"updates.json")
        td=read(folder(r)/"td.json")
        for a,b in [(0,5),*( (i,i+1) for i in range(5)),(4.5,5)]:
            stability.append(window(r,seq,int(a*1e6),int(b*1e6),best[r],updates,td))
    table("curves",seqs)
    return table("stability",stability)


def rates_for(key,part):
    n=len(part)
    seen=Counter()
    for g in part:
        for t in REACH:
            seen[t]+=int(g["kills"]>=t)
    for t in REACH:
        yield dict(key,target=str(t),**rate(seen[t],n))
    for a,b in (*PAIRS,(33,36)):
        yield dict(key,target=f"{a}-{b}",**rate(seen[b],seen[a]))
    for k in ("perfect","clear1","clear2","clear3","play2","play3"):
        yield dict(key,target=k,**rate(sum(g[k] for g in part),n))
    if key["dataset"]=="plus":
        yield dict(key,target="late_accuracy",**rate(sum(g["hits"] for g in part),sum(g["shots"] for g in part)))


def summary(key,part):
    if not part:
        return dict(key,n=0)
    scores=[g["score"] for g in part]
    times=[g["seconds"] for g in part]
    total=lambda k:sum(g[k] for g in part)
    return dict(key,n=len(part),score=mean(scores),median=median(scores),maximum=max(scores),sd=pstdev(scores),
        kills=total("kills")/len(part),seconds=mean(times),median_seconds=median(times),
        stage=max(g["stage"] for g in part),playable=max(g["playable"] for g in part),
        perfect=total("perfect"),kpm=60*total("kills")/sum(times),edge=total("edges")/total("steps"),
        **{k:total(k) for k in ("clear1","clear2","clear3","play2","play3","steps","edges","hits","shots","third_kills")},
        **{f"a{i}":sum(g["counts"][i] for g in part) for i in range(6)})


def compact(g,detail):
    copy={k:g[k] for k in ("score","kills","seconds","stage","seed","steps","playable","counts")}
    return dict(copy,edges=g["left"]+g["right"],perfect=g["perfect_first"],
        shots=detail.get("late_shots",0),hits=detail.get("late_hits",0),third_kills=min(36,max(0,g["kills"]-72)),
        **{f"clear{i}":int(g["clears"]>=i) for i in (1,2,3)},**{f"play{i}":int(g["playable"]>=i) for i in (2,3)})


def collapse(counter,key):
    q=counter["n"]
    vals={k:v/q for k,v in counter.items() if k!="n"}
    def variance(a,b):
        return max(0,vals[b]-vals[a]**2)
    denom=sqrt(variance("chosen","qq")*variance("mc","rr"))
    return dict(key,n=q,**vals,rmse=sqrt(vals["sq"]),
        correlation=div(vals["cross"]-vals["chosen"]*vals["mc"],denom))


def detail_summary(c,key):
    n=c["decisions"]
    data=dict(key,**c,seconds=c["frames"]/60,seconds_to_kill_success=div(c["kill_frames"],60*c["kills"]),
        mean_streak_s=div(c["decisions"],15*c["streaks"]),**rate(c["hits"],c["shots"]))
    for k in ("nearest","edge","lives","height","v","q","gap","fire"):
        data["mean_"+k]=div(c[k],n)
    for i in range(6):
        avg=div(c[f"adv{i}"],n)
        data[f"adv{i}_mean"]=avg
        data[f"adv{i}_sd"]=sqrt(max(0,c[f"adv2_{i}"]/n-avg**2)) if n else None
    return data


def aggregate(p):
    best=read(RESULT/"best.json")
    stability=curves(best)
    parts=defaultdict(list)
    counters=defaultdict(Counter)
    returns=defaultdict(Counter)
    paired={}
    for idx,run in enumerate(ALL):
        i=int(run[-1])
        m=condition(run)
        detail={}
        selected=roles(best[run])
        for d in games(run,"detail"):
            ds,s,t=d["dataset"],d["step"],d["seed"]
            detail[ds,s,t]={k:d[k] for k in ("late_shots","late_hits")}
            for role in ("Best","Final"):
                if selected[role]!=s:
                    continue
                for cohort,ids in groups():
                    if i not in ids:
                        continue
                    if ds!="IL":
                        for item in d["groups"]:
                            counters[m,cohort,role,ds,item["stage"],item["remaining"]].update(item["stats"])
                    for scope,c in d["values"].items():
                        returns[m,cohort,role,d["reason"],scope].update(c)
        per=defaultdict(list)
        for g in games(run,"S","L","IS","IL","plus","follow"):
            ds,s,t=g["dataset"],g["step"],g["seed"]
            c=compact(g,detail.get((ds,s,t),{}))
            for role,u in selected.items():
                if s==u and (ds not in ("plus","follow") or role in ("Best","Final")):
                    per[ds,role].append(c)
        for ds,role in [(k,r) for k in ("plus","follow") for r in ("Best","Final")]:
            per[ds,role]
        for (ds,role),data in per.items():
            for cohort,ids in groups():
                if i in ids:
                    parts[m,cohort,role,ds].extend(data)
        p.tick(idx+1)
    summaries=[]
    reach=[]
    tracking=[]
    for (m,cohort,role,ds),part in parts.items():
        key=dict(method=m,group=cohort,role=role,dataset=ds)
        item=summary(key,part)
        summaries.append(item)
        if part:
            reach.extend(rates_for(key,part))
        if ds!="plus":
            continue
        follow=parts[m,cohort,role,"follow"]
        assert len(follow)==item["clear1"]
        for base in ("all","clear1","play2","clear2","play3"):
            subset=[g for g in follow if base=="all" or g[base]]
            n=len(part) if base=="all" else len(subset)
            for t in (*TRACK,"play2","play3","clear2","clear3","spawn2","spawn3"):
                if isinstance(t,int):
                    k=sum(g["kills"]>=t for g in subset)
                elif t.startswith("spawn"):
                    k=sum(g["stage"]>=int(t[-1]) for g in subset)
                else:
                    k=sum(g[t] for g in subset)
                tracking.append(dict(key,base=base,target=t,**rate(k,n)))
    table("scores",summaries)
    table("reach",reach)
    table("playable",tracking)
    table("remaining",[detail_summary(c,dict(method=m,group=h,role=r,dataset=d,stage=s,remaining=b))
          for (m,h,r,d,s,b),c in counters.items()])
    table("values",[collapse(c,dict(method=m,group=h,role=r,reason=a,scope=b))
          for (m,h,r,a,b),c in returns.items()])
    from .paired import pairing
    pairing(parts,stability)
    save(RESULT/"summary.json",dict(scores=summaries,stability=stability))
