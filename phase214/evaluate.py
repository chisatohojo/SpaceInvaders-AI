"""Freeze all nine choices before independent games. Distinct jobs for conditional follow-up."""
from collections import deque
from hashlib import sha256
import math
from multiprocessing import get_context
from struct import Struct
from phase1.settings import SEEDS
from phase20.common import read,save
from phase20.evaluate import (episode,weights,reward_of,penalty_of,gamma_of,temporal_of,
                              check_schedule,loss_of,VAL)
from phase27.evaluate import select
from phase24.shots import diagnose
from . import (RESULT,WORK,ALL,RUNS,LIMIT,MARKS,MILLIONS,PLUS,INDEPENDENT,
               condition,folder,model,digest)

PACK=Struct("<5i")
STAGES=9*10+6


def metadata(run,s):
    path=model(run,s)
    if getattr(weights(path),"method","O1")!=condition(run):
        raise ValueError("Wrong features")
    check_schedule(path,"LR1",s)
    if (temporal_of(path),loss_of(path),gamma_of(path),len(weights(path)),reward_of(path),penalty_of(path))!=(
            (4,3),"L0",.99,5,"R0",0):
        raise ValueError(f"Model mismatch {path}")
    return digest(path)


def play(job):
    run,dataset,s,kind,seed,*expected=job
    path=model(run,s)
    c=0
    if getattr(weights(path),"method","O1")!=condition(run) or penalty_of(path)!=c:
        raise ValueError("Wrong coefficient")
    prefix=sha256()
    first=None
    lost=[]
    at={}
    raw=net=total=0.
    times=[]
    log=[]
    def track(e,a,r,info):
        nonlocal first,raw,net,total
        delta=info["raw_reward"]
        n=info["life_lost"]
        assert r==delta-c*n
        discount=.99**(e.steps-1)
        raw+=delta*discount
        net+=r*discount
        total+=delta*(1-.99**e.steps)/.01
        if n:
            lost.append([e.steps,e.frames,n,e.kills])
        if first is None:
            if expected:
                log.append(str(a))
            prefix.update(PACK.pack(a,e.score,e.lives,e.frames,e.kills))
            if e.clears:
                first=[e.steps,e.score,e.lives,e.frames,e.kills,prefix.hexdigest()]
                if expected and (expected[0]!=first or expected[1]!="".join(log)):
                    raise ValueError("S+ trace diverged before follow-up")
        if info["stage_clear"]:
            times.append([e.frames,e.lives])
        if e.kills in (18,30,33,35,36,54,66,69,71) and e.kills not in at:
            at[e.kills]=[e.frames,e.lives]
    g=episode((path,s,kind,seed,"R0"),track,ablate=dataset=="ablation")
    penalty=c*sum(l[2] for l in lost)
    assert g["score"]-penalty==g["reward_sum"]
    assert math.isclose(g["mc"],total/g["steps"]-sum(c*n*(1-.99**k)/.01 for k,f,n,b in lost)/g["steps"],abs_tol=1e-8)
    return dict(g,dataset=dataset,run=run,architecture="M1",formation=condition(run),
                losses=lost,penalty=penalty,discounted=net,raw_discounted=raw,raw_mc=total/g["steps"],
                first=first,cleared_at=times,reached={str(k):v for k,v in at.items()},
                censored=g["reason"]!="game_over",actions_sha256=sha256(g["moves"].encode()).hexdigest())


def confirm(g,h):
    if g["first"]!=h["first"] or not h["moves"].startswith(g["moves"]) or g["steps"]!=h["first"][0]:
        raise RuntimeError(f"Tracking mismatch {g['run']} {g['seed']} {g['step']}")


def frames(g):
    from .detail import Events
    run=g["run"]
    obs=Events(g)
    d,shots=diagnose((run,g["dataset"],g,g["moves"],folder(run)),obs,life_penalty=0)
    labels=[]
    for event in obs.losses:
        hit=event["nearby"]
        tag="hit_candidate" if hit else "ground_candidate" if d["ground"] and event["terminal"] else "unknown"
        labels.append([event["frame"],tag,event["frame"]-128 if hit else None,event["lost"]])
    assert sum(n for f,tag,h,n in labels)==sum(x[2] for x in g["losses"])
    assert all((f-1)//4+1==l[0] for (f,*_),l in zip(labels,g["losses"],strict=True))
    return dict(**obs.finish(shots,labels,d),launches=d["launches"],hits=sum(s["result"]=="hit" for s in shots),
                longest_gap=d["longest_gap"],ground=d["ground"],loss_frames=labels,mc_error=d["mc_error"],
                stage_events=obs.timeline if g["dataset"]=="follow" else [])


def preserve(path,data,review):
    if path.exists() or review:
        if read(path)!=data:
            raise ValueError(f"Saved data mismatch {path}")
    else:
        save(path,data)


def batch(p,pool,fn,jobs):
    if not jobs:
        p.tick(1)
        return []
    out=[]
    recent=deque(maxlen=100)
    for i,row in enumerate(pool.imap(fn,jobs,chunksize=4),1):
        out.append(row)
        if "score" in row:
            recent.append(row)
            if i%25==0 or i==len(jobs):
                avg=lambda k:sum(g[k] for g in recent)/len(recent)
                p.data.update(mean_score=avg("score"),mean_reward=avg("reward_sum"),kills=avg("kills"),
                              survival=avg("seconds"),kpm=avg("kills")*60/avg("seconds"),
                              high=max(g["score"] for g in recent),stage=max(g["stage"] for g in recent),
                              clear=sum(g["clears"]>0 for g in recent)/len(recent),
                              max_kills=max(g["kills"] for g in recent),enter_count=sum(g["stage"]>=2 for g in out),
                              cleared2_count=sum(g["clears"]>=2 for g in out),losses=sum(sum(x[2] for x in g["losses"]) for g in recent)/len(recent))
        p.tick(i)
    return out


def evaluation_jobs(run,dataset,steps):
    # SEEDS also has large train and validation ranges. Only public protocols belong here.
    rules={
        "validation":(53,1060,{"V":(VAL,20000000,20)}),
        "formal":(6,780,{"S":(SEEDS["S"],30000000,100),"L":(SEEDS["L"],31000000,30)}),
        "independent":(6,1200,{"S":(INDEPENDENT["S"],54100000,100),"L":(INDEPENDENT["L"],54200000,100)}),
        "plus":(2,2000,{"S":(PLUS,54300000,1000)}),
        "ablation":(2,200,{"L":(INDEPENDENT["L"],54200000,100)})}
    if dataset not in rules or run not in ALL or len(ALL)!=9 or len(set(ALL.values()))!=3:
        raise ValueError("Unexpected cohort")
    limit,maximum,groups=rules[dataset]
    if not 0<len(steps)<=limit or len(set(steps))!=len(steps) or any(s not in MARKS for s in steps):
        raise ValueError("Unexpected models")
    for seeds,start,n in groups.values():
        if not isinstance(seeds,range) or seeds!=range(start,start+n):
            raise ValueError("Invalid seed range")
    count=len(steps)*sum(n for _,_,n in groups.values())
    if count>maximum or count>2000:
        raise ValueError("Too many jobs")
    return [(run,dataset,s,k,t) for s in steps for k,(seeds,_,_) in groups.items() for t in seeds]


def evaluate(p,review):
    """A verified, completed unit can be reused on resume only; review always executes."""
    resume=not review and (WORK/"started.json").exists()
    def signature(run):
        return {n:digest(x) for n,x in (("games",RESULT/run/"games.json"),
            ("moves",WORK/run/"moves.json"),("details",WORK/run/"details.json"),
            ("selection",RESULT/run/"selection.json"))}

    audit={}
    with get_context("spawn").Pool(6) as pool:
        for i,run in enumerate(ALL):
            home=RESULT/run
            tasks=evaluation_jobs(run,"validation",MARKS)
            p.stage(i,STAGES,run,"全53モデルの検証・生得点で選定",len(tasks))
            hashes={str(s):metadata(run,s) for s in MARKS}
            saved=read(home/"selection.json")
            if resume and saved and saved["sha256"]==hashes and (WORK/run/"validation.json").exists():
                p.tick(len(tasks))
                continue
            rows=batch(p,pool,play,tasks)
            best=select(rows)
            if run not in RUNS:
                assert read(folder(run)/"selection.json")["best"]==best
            preserve(home/"selection.json",dict(best=best,sha256=hashes),review)
            save(WORK/run/"validation.json",rows)
        for i,run in enumerate(ALL):
            home=RESULT/run
            best=read(home/"selection.json")["best"]
            steps=list(dict.fromkeys((*MILLIONS,best)))
            roles=list(dict.fromkeys((LIMIT,best)))
            rows=read(WORK/run/"validation.json")
            index=9+i*9
            marker=WORK/run/"evaluated.json"
            cached=read(marker) if resume else None
            if cached and cached["hashes"]==signature(run):
                p.stage(index+8,STAGES,run,"完了済み評価の照合",1)
                audit[run]=cached["audit"]
                p.tick(1)
                continue
            for j,(dataset,title) in enumerate([("formal","正式 S・L"),("independent","独立 S・L"),
                                               ("plus","追加 S+ 第1面")]):
                jobs=evaluation_jobs(run,dataset,roles if j==2 else steps)
                p.stage(index+j,STAGES,run,title,len(jobs))
                rows.extend(batch(p,pool,play,jobs))
            if run in RUNS:
                jobs=evaluation_jobs(run,"ablation",roles)
                p.stage(index+3,STAGES,run,"追加144列を無効化・独立 L",len(jobs))
                rows.extend(batch(p,pool,play,jobs))
            passes=[g for g in rows if g["dataset"]=="plus" and g["clears"]]
            assert len(passes)<=2000 and all(g["seed"] in PLUS and g["step"] in roles for g in passes)
            jobs=[(run,"follow",g["step"],"L",g["seed"],g["first"],g["moves"]) for g in passes]
            p.stage(index+4,STAGES,run,"突破した全例の第2面追跡",max(1,len(jobs)))
            follow=batch(p,pool,play,jobs)
            for g,h in zip(passes,follow,strict=True):
                confirm(g,h)
            rows.extend(follow)
            assert len(rows)<=7240
            jobs=[(run,g["dataset"],g["step"],g["kind"],g["seed"]) for g in rows]
            p.stage(index+5,STAGES,run,"全試合の再評価・行動列照合",len(jobs))
            if batch(p,pool,play,jobs)!=rows:
                raise RuntimeError("Re-evaluation differs")
            p.stage(index+6,STAGES,run,"対照・保存値の照合",len(rows))
            old=0
            if run not in RUNS:
                for g in read(folder(run)/"games.json"):
                    if g["dataset"]=="independent":
                        continue
                    x=rows[old]
                    assert all(x[k]==v for k,v in g.items() if k!="run"),(run,old,g)
                    old+=1
                assert old==sum(g["dataset"] in ("validation","formal") for g in rows)
            p.tick(len(rows))
            detail=[g for g in rows if g["dataset"]!="validation"]
            p.stage(index+7,STAGES,run,"単フレーム・判断境界・残敵数別の照合",len(detail))
            details=[]
            for g,x in zip(detail,batch(p,pool,frames,detail),strict=True):
                details.append(x.pop("detail"))
                g.update(x)
            preserve(WORK/run/"details.json",details,False)
            del details
            p.stage(index+8,STAGES,run,"記録保存とハッシュ検算",len(rows))
            moves=[g.pop("moves") for g in rows]
            preserve(home/"games.json",rows,review)
            preserve(WORK/run/"moves.json",moves,False)
            audit[run]=dict(best=best,old=old,games=len(rows),matched_prefixes=len(follow),
                 steps=sum(g["steps"] for g in rows),mc_max_error=max(g["mc_error"] for g in detail),
                 **{k:sum(g["dataset"]==k for g in rows) for k in ("validation","formal","independent","plus","follow","ablation")})
            if not review:
                save(marker,dict(hashes=signature(run),audit=audit[run]))
            print(run,audit[run],flush=True)
            p.tick(len(rows))
    preserve(RESULT/"audit.json",audit,review)
    actual=sum(r["games"]-r["follow"]-r["ablation"] for r in audit.values())
    preserve(RESULT/"counts.json",dict(planned=45360,actual=actual,shared=45360-actual,
        follow=sum(r["follow"] for r in audit.values()),ablation=sum(r["ablation"] for r in audit.values()),
        repeated=sum(r["games"] for r in audit.values())),review)
    from .analysis import report
    from .traces import generate
    from .audit import historical
    historical(p)
    report(p)
    generate(p,review)
