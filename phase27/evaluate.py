"""Frozen checkpoints. Never allow evaluation or analysis to update the learner."""
from hashlib import sha256
from multiprocessing import get_context
from statistics import mean
from phase20.common import save,read
from phase20.evaluate import episode,VAL,check_schedule,temporal_of
from phase1.settings import SEEDS
from phase24.shots import diagnose
from . import BASE,RESULT,WORK,OLD_RESULT,OLD_WORK,MARKS,MILLIONS,INDEPENDENT,RUNS,model


def select(games):
    points={s:mean(g["score"] for g in games if g["step"]==s and g["kind"]=="V") for s in MARKS}
    return max(points,key=points.get)


def play(job):
    run,dataset,step,kind,seed=job
    result=episode((model(run,step),step,kind,seed,"R0"))
    return dict(result,dataset=dataset,run=run,actions_sha256=sha256(result["moves"].encode()).hexdigest())


def frame(g,path=None,observer=None):
    d,shots=diagnose((g["run"],g["dataset"],g,g["moves"],path or RESULT/g["run"]),observer or (lambda q:None))
    d["bins"]=[]
    for lo,hi in ((0,36),(19,36),(7,18),(1,6)):
        sub=[s for s in shots if lo<=s["remaining"]<=hi]
        hits=[s["delay"] for s in sub if s["result"]=="hit"]
        d["bins"].append(dict(lo=lo,hi=hi,launches=len(sub),hits=len(hits),frames=sum(hits),
                              wall=sum(s["result"]=="wall" for s in sub),miss=sum(s["result"]=="miss" for s in sub)))
    return d


def compare_old(run,rows):
    old=read(OLD_RESULT/run/"games.json")
    moves=read(OLD_WORK/run/"moves.json")
    ref={(g["step"],g["kind"],g["seed"]):(g,m) for g,m in zip(old,moves,strict=True)}
    n=0
    for g in rows:
        if g["dataset"]=="independent" or g["step"]>BASE:
            continue
        key=(g["step"],g["kind"],g["seed"])
        if key not in ref and g["step"]!=BASE:
            continue
        orig,act=ref[key]
        if act!=g["moves"] or any(g[k]!=orig[k] for k in orig if k in g):
            raise ValueError(f"Existing replay mismatch {run} {key}")
        n+=1
    assert n>=len(VAL)*13+130
    return n


def evaluate(p,review=False):
    # Use one process pool after training, without loading torch in the workers.
    units=5*len(RUNS)+2
    audit={}
    with get_context("spawn").Pool(6) as pool:
        for i,run in enumerate(RUNS):
            d=RESULT/run
            for s in MARKS:
                check_schedule(model(run,s),"LR1",s)
                assert temporal_of(model(run,s))==(4,3)
            tasks=[(run,"validation",s,"V",seed) for s in MARKS for seed in VAL]
            p.stage(5*i,units,run,"検証　全保存モデル × 20試合",len(tasks))
            rows=p.batch(pool,play,tasks)
            best=select(rows)
            key=dict(best=best,criterion="V mean, earliest tie including zero")
            if review:
                assert read(d/"selection.json")==key
            else:
                save(d/"selection.json",key)
            for j,(dataset,group,title) in enumerate([("formal",SEEDS,"正式評価"),("independent",INDEPENDENT,"独立評価")],1):
                jobs=[(run,dataset,s,k,t) for s in dict.fromkeys((*MILLIONS,best)) for k in "SL" for t in group[k]]
                p.stage(5*i+j,units,run,title+"　S・L　100万〜500万手とBest",len(jobs))
                rows.extend(p.batch(pool,play,jobs))
                tasks.extend(jobs)
            p.stage(5*i+3,units,run,"再現性検証　再推論と行動列照合",len(tasks))
            if p.batch(pool,play,tasks)!=rows:
                raise RuntimeError("Re-evaluation mismatch")
            public=[{k:v for k,v in g.items() if k!="moves"} for g in rows]
            output=d/"games.json"
            if review or output.exists():
                if read(output)!=public:
                    raise RuntimeError("Saved evaluation mismatch")
            else:
                save(output,public)
            save(WORK/run/"moves.json",[g["moves"] for g in rows])
            p.stage(5*i+4,units,run,"事後分析　発射・被弾候補と割引収益",len(rows))
            details=p.batch(pool,frame,rows)
            save(WORK/run/"frames.json",details)
            audit[run]=dict(old_games=compare_old(run,rows),repeated_games=len(rows),
                actions=sum(g["steps"] for g in rows),mc_max_error=max(r["mc_error"] for r in details),
                **{ds:sum(r["dataset"]==ds for r in rows) for ds in ("validation","formal","independent")})
            print(run,audit[run],flush=True)
    if review:
        save(WORK/"review.json",audit)
        return
    save(RESULT/"audit.json",audit)
    from .analysis import report
    p.stage(units-2,units,"集計","事後分析　学習曲線・安定性・比較表",3)
    report(p)
