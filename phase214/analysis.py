"""Game-level comparisons. Bootstrap clusters are game seeds shared across all nine fixed agents."""
from collections import defaultdict,Counter
from statistics import mean,median,pstdev
import math
import numpy as np
from phase20.analysis import table
from phase20.common import read,save
from phase20.plot import graph
from phase27.analysis import TICKS
from . import ALL,METHODS,MARKS,MILLIONS,LIMIT,RESULT,folder,condition,CONFIG,TRACK,REACH,PAIRS,RUNS,WORK,model
from .evaluate import STAGES

COLORS={"O1":("#206395",""),"O4-B":("#00755c",""),"O4-X":("#bd511b","")}
ROLES=("Best","Final")


def div(a,b):
    return a/b if b else None


def avg(xs):
    v=[x for x in xs if x is not None]
    return mean(v) if v else None


def wilson(x,n):
    if not n:
        return None,None
    z=1.95996398454
    p=x/n
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return tuple((p+z*z/(2*n)+a*radius)/(1+z*z/n) for a in (-1,1))


def values(rows):
    sums=Counter()
    for g in rows:
        sums.update(g["values"])
    n=sums["n"]
    if not n:
        return dict(steps=0,q=None,mc=None,mae=None,bias=None,rmse=None,correlation=None,raw_mc=None)
    q,m=sums["q"]/n,sums["mc"]/n
    return dict(steps=n,q=q,mc=m,mae=sums["abs_error"]/n,bias=q-m,rmse=(sums["squared_error"]/n)**.5,
                correlation=div(sums["qm"]/n-q*m,math.sqrt(max(0,sums["qq"]/n-q*q)*max(0,sums["mm"]/n-m*m))),
                raw_mc=sum(g["raw_mc"]*g["steps"] for g in rows)/n)


def summarize(rows):
    n=len(rows)
    total=lambda k:sum(g[k] for g in rows)
    scores=[g["score"] for g in rows]
    means=defaultdict(list)
    for g in rows:
        means[g["run"]].append(g["score"])
    frames=round(60*total("seconds"))
    def at(g):
        return g["reached"].get("30",[None,None])[1]
    times=[g["loss_frames"][0][0]/60 if g.get("loss_frames") else g["losses"][0][1]/60 for g in rows if g["losses"]]
    labels=Counter(t for g in rows for f,t,h,l in g.get("loss_frames",[]))
    detailed="launches" in rows[0]
    steps=total("steps")
    acts=[sum(g["counts"][i] for g in rows)/steps for i in range(6)]
    return dict(low=min(scores),kills_max=max(g["kills"] for g in rows),survival_max=max(g["seconds"] for g in rows),
            stage_max=max(g["stage"] for g in rows),ppm=sum(scores)*3600/frames,
            first_loss_kills=avg(g["losses"][0][3] for g in rows if g["losses"]),
            **{f"lives_at{k}":avg(g["reached"].get(str(k),[None,None])[1] for g in rows) for k in (18,30,35,36)},
            **{f"a{i}":v for i,v in enumerate(acts)},move=sum(acts[2:]),stationary_fire=acts[1],
            outward=div(total("outward"),total("edge")) if detailed else None,
            repeated_max_s=max(g["same_action"] for g in rows)/15 if detailed else None,
            repeated_mean_max_s=total("same_action")/(15*n) if detailed else None,
            shots=total("launches") if detailed else None,hits=total("hits") if detailed else None,
            late_shots=total("late_shots") if detailed else None,late_hits=total("late_hits") if detailed else None,
            late_accuracy=div(total("late_hits"),total("late_shots")) if detailed else None,
            n=n,score=mean(scores),median=median(scores),high=max(scores),sd=pstdev(scores),
            seed_sd=pstdev([mean(v) for v in means.values()]) if len(means)>1 else None,
            kills=total("kills")/n,seconds=frames/(60*n),kpm=total("kills")*3600/frames,
            fire=sum(g["counts"][i] for i in (1,4,5) for g in rows)/total("steps"),
            launches_min=total("launches")*3600/frames if detailed else None,
            accuracy=div(total("hits"),total("launches")) if detailed else None,
            longest_gap_mean=total("longest_gap")/n if detailed else None,
            longest_gap_max=max(g["longest_gap"] for g in rows) if detailed else None,
            left=total("left")/total("steps"),right=total("right")/total("steps"),
            clear1=sum(g["clears"]>0 for g in rows),clear2=sum(g["clears"]>1 for g in rows),
            clear3=sum(g["clears"]>2 for g in rows),perfect=total("perfect_first"),
            timeout=sum(g["reason"]=="time_limit" for g in rows),first_loss_n=len(times),first_loss_s=avg(times),
            lives30=avg(at(g) for g in rows),two_at30=sum((at(g) or 0)>=2 for g in rows),
            losses=sum(x[2] for g in rows for x in g["losses"])/n,penalty=total("penalty")/n,
            reward=total("reward_sum")/n,discounted=total("discounted")/n,raw_discounted=total("raw_discounted")/n,
            **{k:labels[k] if detailed else None for k in ("hit_candidate","ground_candidate","unknown")},
            ground_endings=total("ground") if detailed else None)


def indicators(g):
    reached=lambda k:int(g["kills"]>=k)
    clear=int(g["clears"]>0)
    a={k:reached(k) for k in REACH}
    assert clear==a[36]
    fields={str(k):(v,1) for k,v in a.items()}
    fields["two_at30"]=(int(g["reached"].get("30",[0,0])[1]>=2),1)
    for lo,hi in PAIRS:
        fields[f"{lo}_to_{hi}"]=(a[hi],a[lo])
    for k in range(1,4):
        fields[f"clear{k}"]=(int(g["clears"]>=k),1)
    fields["perfect"]=(g["perfect_first"],1)
    if "hits" in g:
        fields["accuracy"]=(g["hits"],g["launches"])
        fields["late_accuracy"]=(g["late_hits"],g["late_shots"])
    return fields


def intervals(rows,key):
    data=[indicators(g) for g in rows]
    for metric in data[0]:
        x,n=map(sum,zip(*(a[metric] for a in data)))
        lo,hi=wilson(x,n)
        yield dict(key,metric=metric,count=x,n=n,rate=div(x,n),low=lo,high=hi)


def paired(groups,role,ds):
    spec=CONFIG["evaluation"]["bootstrap"]
    plus=ds=="plus"
    B=spec["Splus" if plus else "L"]
    n=1000 if plus else 100
    rng=np.random.default_rng(spec["seed"])
    # Each column is a shared game seed. Counts allow pooled ratios of sums.
    counts=rng.multinomial(n,np.full(n,1/n),size=B).astype(float)
    previous={}
    for method in METHODS:
        rows=groups[method,ds,role]
        seeds=sorted(set(g["seed"] for g in rows))
        assert len(seeds)==n and len(rows)==3*n
        byrun=defaultdict(list)
        for g in rows:
            byrun[g["run"]].append(g)
        assert all([g["seed"] for g in r]==seeds for r in byrun.values())
        def measures(g):
            metrics=indicators(g)
            metrics.update({k:(g[k],1) for k in ("score","kills","seconds")})
            if plus:
                metrics.update({f"follow_{k}":(g.get("track",{}).get(k,0),int(g["clears"]>0)) for k in ("entered","54","66","clear2")})
            return metrics
        keys=list(measures(rows[0]))
        arr=np.array([list(measures(g).values()) for g in rows],float).reshape(3,n,-1).sum(axis=0)
        sums=np.vstack([arr.sum(axis=0),counts@arr])
        with np.errstate(invalid="ignore",divide="ignore"):
            est=sums[:,::2]/sums[:,1::2]
        for name,delta in [("absolute",est)]+[(k,est-v) for k,v in previous.items()]:
            for j,k in enumerate(keys):
                valid=delta[1:,j][np.isfinite(delta[1:,j])]
                lo,hi=map(float,np.quantile(valid,[.025,.975])) if len(valid) else (None,None)
                yield dict(method=method,base=name,role=role,dataset=ds,metric=k,
                           difference=float(delta[0,j]) if np.isfinite(delta[0,j]) else None,low=lo,high=hi,
                           valid=len(valid),draws=B)
        previous[method]=est


def follow_stats(rows,key):
    entered=sum(g["stage"]>=2 for g in rows)
    outcomes=dict(entered=entered,**{f"k{k}":sum(g["kills"]>=k for g in rows) for k in TRACK},
                  clear2=sum(g["clears"]>=2 for g in rows),third=sum(g["stage"]>=3 for g in rows))
    for metric,x in outcomes.items():
        yield dict(key,metric=metric,count=x,cleared_first=len(rows),entered_second=entered,
                   low=wilson(x,len(rows))[0],high=wilson(x,len(rows))[1],per_clear=div(x,len(rows)),per_entry=div(x,entered),
                   max_stage=max((g["stage"] for g in rows),default=None))


def stability(run,curve,best):
    home=folder(run)
    td=read(home/"td.json")
    updates=read(home/"updates.json")
    vals=[g["score"] for g in curve]
    episodes=read(home/"episodes.json")
    if run not in RUNS:
        extra=read(RESULT/run/"training_detail.json")
        for g,x in zip(episodes,extra,strict=True):
            assert g["seed"]==x["seed"]
            g.update(x)
    assert all(g["score"]-g["penalty"]==g["reward_sum"] for g in episodes)
    i=max(range(len(vals)),key=lambda j:max(vals[:j+1])-vals[j])
    peak=vals.index(max(vals[:i+1]))
    recover=next((MARKS[j]-MARKS[i] for j in range(i,len(vals)) if vals[j]>=vals[peak]),None)
    return dict(drawdown=vals[peak]-vals[i],peak=MARKS[peak],trough=MARKS[i],recovery= recover,
           loss=mean(d["loss"] for d in td),best_step=best,kill_max=max(g["kills"] for g in episodes),
           wave2=sum(g["clears"]>=2 for g in episodes),run=run,best=best,best_score=max(vals),final=vals[-1],drop=max(vals)-vals[-1],
           auc=float(np.trapezoid(vals,MARKS)/LIMIT),grad=mean(d["grad_norm"] for d in td),
           clip=sum(d["clipped"] for d in td)/sum(d["updates"] for d in td),
           td_mae=mean(d["all"]["mae"] for d in td),adam=mean(d["delta_norm"] for d in updates),
           games=len(episodes),first=sum(g["clears"]>=1 for g in episodes),
           second=sum(g["stage"]>=2 for g in episodes),late_games=sum(g["reached_late2"] for g in episodes),
           late_decisions=sum(g["late2"] for g in episodes),max_score=max(g["score"] for g in episodes))


def report(p):
    p.stage(STAGES-3,STAGES,"集計","生存と攻撃・第2面追跡・学習曲線",len(ALL))
    groups=defaultdict(list)
    tables=defaultdict(list)
    from .summaries import details,dependencies,shared
    for i,run in enumerate(ALL,1):
        name=condition(run)
        d=RESULT/run
        best=read(d/"selection.json")["best"]
        bykey=defaultdict(list)
        for g in read(d/"games.json"):
            bykey[g["dataset"],g["kind"],g["step"]].append(g)
        details(run,bykey,tables,best)
        for s in set((LIMIT,best)):
            follow={g["seed"]:g for g in bykey["follow","L",s]}
            for g in bykey["plus","S",s]:
                if g["clears"]:
                    h=follow[g["seed"]]
                    g["track"]={"entered":int(h["stage"]>=2),"54":int(h["kills"]>=54),
                                "66":int(h["kills"]>=66),"clear2":int(h["clears"]>=2)}
        curve=[dict(run=run,step=s,**summarize(bykey["validation","V",s])) for s in MARKS]
        tables["learning"].extend(curve)
        tables["stability"].append(stability(run,curve,best))
        for ds in ("formal","independent","plus","follow","ablation"):
            for k in ("S" if ds=="plus" else "L" if ds in ("follow","ablation") else "SL"):
                for role in (ROLES if ds in ("plus","follow","ablation") else (*MILLIONS[:-1],*ROLES)):
                    s=best if role=="Best" else LIMIT if role=="Final" else role
                    rows=bykey[ds,k,s]
                    tag=ds+k if ds in ("formal","independent") else ds
                    groups[name,tag,role].extend(rows)
        p.tick(i)
    for (name,ds,role),all_rows in groups.items():
        for run in [r for r in ALL if condition(r)==name]+["all"]:
            part=[g for g in all_rows if run=="all" or run==g["run"]]
            key=dict(method=name,dataset=ds,role=role,run=run)
            if ds=="follow":
                tables["follow"].extend(follow_stats(part,key))
            if not part:
                continue
            tables["scores"].append(dict(key,**summarize(part)))
            for boundary in ("complete","censored"):
                sub=[g for g in part if g["censored"]==(boundary=="censored")]
                tables["value"].append(dict(key,boundary=boundary,games=len(sub),**values(sub)))
            tables["reach"].extend(intervals(part,key))
            if ds=="plus":
                for lives in range(4):
                    sub=[g for g in part if g["reached"].get("30",[0,None])[1]==lives]
                    x=sum(bool(g["clears"]) for g in sub)
                    lo,hi=wilson(x,len(sub))
                    tables["lives"].append(dict(key,lives=lives,n=len(sub),clears=x,rate=div(x,len(sub)),low=lo,high=hi))
            if run!="all" and role in ROLES and ds in ("plus","independentL","follow"):
                for g in part:
                    for j,((step,f,n,kills),(frame,label,hit,_)) in enumerate(zip(g["losses"],g["loss_frames"],strict=True),1):
                        tables["losses"].append(dict(key,seed=g["seed"],order=j,step=step,frame=frame,
                              lost=n,kills=kills,classification=label,hit_frame=hit,remaining_lives_at30=g["reached"].get("30",[None,None])[1]))
    p.stage(STAGES-2,STAGES,"対応比較","ゲームseed単位の再抽出・図表",4)
    for i,(role,ds) in enumerate((r,d) for r in ROLES for d in ("plus","independentL")):
        tables["contrasts"].extend(paired(groups,role,ds))
        p.tick(i+1)
    dependencies(tables)
    shared(tables,p)
    for name,data in tables.items():
        if not data:
            continue
        table(name,data,RESULT)
        if name!="losses":
            save(RESULT/(name+".json"),data)
    charts(tables)
    from .publish import publish
    publish()


def charts(t):
    rows=[]
    for code in METHODS:
        for s in MARKS:
            part=[r for r in t["learning"] if condition(r["run"])==code and r["step"]==s]
            rows.append(dict(run=code,step=s,**{k:mean(r[k] for r in part) for k in ("score","seconds","kpm")}))
    graph(RESULT/"learning.svg",rows,"検証20試合 × 学習3 seed　｜　学習手数別",
          [("score","平均生得点",False),("seconds","平均生存秒数",False),("kpm","撃破 / 分",False)],COLORS,TICKS)
    for role in ROLES:
        path=[dict(run=r["method"],step=int(r["metric"]),count=r["count"]) for r in t["reach"]
              if r["dataset"]=="plus" and r["metric"].isdigit() and r["role"]==role and r["run"]=="all"]
        lives=[dict(run=r["method"],step=r["lives"],count=r["n"],wins=r["clears"]) for r in t["lives"]
               if r["role"]==role and r["run"]=="all"]
        graph(RESULT/f"path_{role}.svg",path,f"S+ {role}　｜　3,000試合中の到達数",
              [("count","到達した試合数",False)],COLORS,{k:str(k) for k in (1,10,18,25,30,36)})
        graph(RESULT/f"lives_{role}.svg",lives,f"S+ {role}　｜　30体到達時の残機別",
              [("count","30体到達数",False),("wins","第1面突破数",False)],COLORS,{i:f"{i}機" for i in range(4)})
