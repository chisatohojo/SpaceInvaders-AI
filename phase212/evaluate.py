"""Selection is frozen from validation only. Every public game gets an independent rerun."""
from hashlib import sha256
from multiprocessing import get_context
from phase20.common import read,save
from phase20.evaluate import weights,episode,VAL,check_schedule,temporal_of,gamma_of,loss_of
from phase27.evaluate import select
from phase1.settings import SEEDS
from . import RUNS,TARGET,ALL,WORK,RESULT,MARKS,MILLIONS,INDEPENDENT,model,folder
from .edge import inspect as diagnose,aggregate
from . import FACTORS


def play(job):
    run,dataset,step,kind,seed=job
    g=episode((model(run,step),step,kind,seed,"R0"))
    return dict(g,dataset=dataset,run=run,architecture=run[:2],actions_sha256=sha256(g["moves"].encode()).hexdigest())


def compare_old(run,rows):
    old=[g for g in read(folder(run)/"games.json") if g["dataset"]!="independent"]
    fresh=[g for g in rows if g["dataset"]!="independent"]
    if len(old)!=len(fresh):
        raise ValueError("Original game count")
    for g,r in zip(old,fresh,strict=True):
        if any(g[k]!=r[k] for k in g if k!="run"):
            raise ValueError(f"Existing stats or action hash differ {run} {g['step']} {g['seed']}")
    return len(old)


def evaluate(p,review=False):
    units=8*len(ALL)+4
    audit={}
    with get_context("spawn").Pool(6) as pool:
        for i,run in enumerate(ALL):
            d=RESULT/run
            for s in MARKS:
                path=model(run,s)
                check_schedule(path,"LR1",s)
                assert temporal_of(path)==(4,3) and loss_of(path)=="L0" and gamma_of(path)==.99
                assert (len(weights(path))==5)==run.startswith("M1")
                if run in RUNS:
                    import numpy as np
                    with np.load(path) as f:
                        assert int(f["multiplier"])==FACTORS[run[3:5]]
                        assert str(f["replay_id"])==run[3:5] and float(f["late_target"])==TARGET[run[3:5]]
            tasks=[(run,"validation",s,"V",seed) for s in MARKS for seed in VAL]
            p.stage(8*i,units,run,"検証　全保存モデル × 20試合",len(tasks))
            rows=p.batch(pool,play,tasks)
            best=select(rows)
            key=dict(best=best,criterion="V mean, earliest tie including zero")
            if run not in RUNS:
                assert read(folder(run)/"selection.json")["best"]==best
            if review or (d/"selection.json").exists():
                assert read(d/"selection.json")==key
            else:
                save(d/"selection.json",key)
            for j,(dataset,group,title) in enumerate([("formal",SEEDS,"正式評価"),("independent",INDEPENDENT,"独立評価")],1):
                jobs=[(run,dataset,s,k,t) for s in dict.fromkeys((*MILLIONS,best)) for k in "SL" for t in group[k]]
                p.stage(8*i+j,units,run,title+"　S・L　100万〜500万手とBest",len(jobs))
                rows.extend(p.batch(pool,play,jobs))
                tasks.extend(jobs)
            p.stage(8*i+3,units,run,"再現性検証　再推論と行動列照合",len(tasks))
            if p.batch(pool,play,tasks)!=rows:
                raise RuntimeError("Re-evaluation mismatch")
            old=compare_old(run,rows) if run not in RUNS else 0
            public=[{k:v for k,v in g.items() if k!="moves"} for g in rows]
            output=d/"games.json"
            if review or output.exists():
                if read(output)!=public:
                    raise RuntimeError("Saved evaluation mismatch")
            else:
                save(output,public)
            save(WORK/run/"moves.json",[g["moves"] for g in rows])
            p.stage(8*i+4,units,run,"事後分析　価値分解・状況別行動・被弾候補",len(rows))
            details=p.batch(pool,diagnose,rows)
            details,edges=map(list,zip(*details))
            save(WORK/run/"frames.json",details)
            save(WORK/run/"edge.json",edges)
            del edges
            audit[run]=dict(best=best,old_games=old,repeated_games=len(rows),
                actions=sum(g["steps"] for g in rows),mc_max_error=max(r["mc_error"] for r in details),
                **{ds:sum(r["dataset"]==ds for r in rows) for ds in ("validation","formal","independent")})
            from .plus import evaluate_plus
            audit[run].update(evaluate_plus(pool,p,8*i+5,units,run,best,review))
            print(run,audit[run],flush=True)
            del details
        from .endgame import analyze
        analyze(pool,p,units)
    aggregate(p,units)
    save((WORK/"review.json") if review else (RESULT/"audit.json"),audit)
    from .analysis import report
    p.stage(units-2,units,"集計","事後分析　6方式と学習安定性",7)
    report(p,review)
