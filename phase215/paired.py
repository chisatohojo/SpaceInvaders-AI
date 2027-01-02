"""Equal weight per training seed. Share every sampled game index between all methods and seeds."""
from statistics import mean,stdev,median
import numpy as np
from phase20.common import save
from . import GROUPS,METHODS,RESULT
from .io import table


def vector(g,f):
    n=g["kills"]
    return (g["score"],n,g["seconds"],int(n>=18),int(n>=30),int(n>=36),g["hits"],g["shots"],
            int(f["playable"]>=2),max(0,min(36,f["kills"]-36)),int(f["kills"]>=72))


def ratios(t):
    idx=[0,1,2,3,4,5,4,5,6,8,9,9,10]
    a=t[...,idx]
    den=np.ones(a.shape)
    den[...,6:9]=t[...,[3,4,7]]
    den[...,11]=t[...,8]
    return np.divide(a,den,out=np.full_like(a,np.nan),where=den!=0)


LABELS="score kills survival reach18 reach30 clear1 r18_30 r30_36 accuracy control2 depth2 depth2_if_control clear2".split()


def stats(arr):
    v=[float(x) for x in arr if np.isfinite(x)]
    return dict(n=len(v),mean=mean(v) if v else None,median=median(v) if v else None,
        sd=stdev(v) if len(v)>1 else None,minimum=min(v,default=None),maximum=max(v,default=None),
        x_wins=sum(x>0 for x in v),ram_wins=sum(x<0 for x in v),ties=sum(x==0 for x in v))


def interval(x):
    x=x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else [None,None]


def pairing(parts,stability):
    rng=np.random.default_rng(215015)
    rows=[]
    paired=[]
    leave=[]
    def report(role,dataset,name,values,reps=None):
        diff=values[1]-values[0]
        key=dict(role=role,dataset=dataset,metric=name)
        for j,d in enumerate(diff):
            rows.append(dict(key,seed=j+1,O1=values[0,j] if np.isfinite(values[0,j]) else None,
                        X=values[1,j] if np.isfinite(values[1,j]) else None,diff=d if np.isfinite(d) else None))
        for cohort,ids in GROUPS.items():
            idx=np.array(ids)-1
            summary=stats(diff[idx])
            v=diff[idx][np.isfinite(diff[idx])]
            a,b=interval(rng.choice(v,size=(10000,len(v))).mean(1)) if v.size else (None,None)
            low,high=(None,None) if reps is None or not len(v) else interval(
                reps[:,idx[np.isfinite(diff[idx])]].mean(axis=1))
            paired.append(dict(key,group=cohort,**summary,train_low=a,train_high=b,game_low=low,game_high=high))
            if cohort=="C":
                for i in ids:
                    rest=stats(np.delete(diff,i-1))
                    leave.append(dict(key,excluded=i,**rest,flip=bool((rest["mean"] or 0)*(summary["mean"] or 0)<0)))
    for name,n,draws in (("IL",100,5000),("plus",1000,2000)):
        matrix=[]
        for role in ("Best","Final"):
            for m in METHODS:
                for i in GROUPS["C"]:
                    k=(m,f"S{i}",role)
                    by={g["seed"]:g for g in parts[k+("follow",)]} if name=="plus" else {}
                    vals=parts[k+(name,)]
                    start=55200000 if name=="IL" else 55300000
                    assert [g["seed"] for g in vals]==list(range(start,start+n))
                    matrix.append([vector(g,by.get(g["seed"],g)) for g in vals])
        values=np.array(matrix,dtype=float).reshape(2,2,6,n,-1)
        estimates=ratios(values.mean(axis=3))
        samples=[]
        flat=values.transpose(3,0,1,2,4).reshape(n,-1)
        for j in range(0,draws,100):
            weights=rng.multinomial(n,np.full(n,1/n),size=100)
            samples.append(ratios((weights@flat/n).reshape(100,2,2,6,-1)))
        boot=np.concatenate(samples)
        for j,r in enumerate(("Best","Final")):
            for i,label in enumerate(LABELS):
                # Primary survival and score are measured in IL. Conditioning on reaching
                # the second stage is reported only on the S+ follow-up sample.
                if name=="IL" and i>7:
                    continue
                report(r,name,label,estimates[j,:,:,i],boot[:,j,1,:,i]-boot[:,j,0,:,i])
    for a,b,keys in [(0,5000000,("auc","best_minus_final","drawdown")),(4000000,5000000,("auc","sd","drawdown","change"))]:
        for k in keys:
            lookup={r["run"]:r[k] for r in stability if r["start"]==a and r["end"]==b}
            report("curve","validation",f"{k}_{a}",np.array([[lookup[f"{m}-S{i}"] for i in range(1,7)] for m in METHODS]))
    table("paired",rows)
    table("paired_summary",paired)
    table("leave_one_out",leave)
    save(RESULT/"paired.json",dict(seeds=rows,groups=paired,leave=leave))
