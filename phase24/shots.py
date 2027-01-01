"""Read-only frame diagnostics. Never imported by the agent or the environment."""
from hashlib import sha256
from statistics import mean,median
from phase20.common import STEPS, read, save
from phase20.evaluate import episode
from phase21.diagnostics import inspect
from . import ALL,WORK,RESULT,folder,GAMMAS


def diagnose(job,q_observer=None,*,life_penalty=None):
    run,source,g,moves,*paths=job
    path=paths[0] if paths else folder(run)
    if moves is None:
        mark=g.get("step",STEPS)
        moves=episode((path/f"{mark:07d}.npz",mark,g["kind"],g["seed"]))["moves"]
    if "actions_sha256" in g:
        assert sha256(moves.encode()).hexdigest()==g["actions_sha256"]
    shots=[]
    active=None
    last_fire=None
    max_gap=last_score=0
    def observe(frame,action,prev,r,points):
        nonlocal active,last_fire,last_score,max_gap
        if hasattr(q_observer,"on_frame"):
            q_observer.on_frame(frame,action,prev,r)
        if action in "145" and frame%4==1:
            last_fire=frame
        if points:
            max_gap=max(max_gap,frame-last_score-1)
            last_score=frame
        # RAM 85 is normally 246 between shots. Direct wall contacts can skip Y=85.
        wall=r[85]==127 and prev[85]!=127 and prev[43:70]!=r[43:70]
        if prev[85]==246 and (r[85]==85 or wall):
            active=dict(frame=frame,remaining=prev[17],result="unknown",
                        interval=frame-shots[-1]["frame"] if shots else None,
                        command=frame-last_fire if last_fire is not None else None)
            shots.append(active)
        if active is None:
            return
        if prev[17]==r[17]+1 and points>0 and r[85]==246:
            result="hit"
        elif wall:
            result="wall"
        elif points==200:
            result="bonus"
        elif r[85]==246:
            result="miss" if prev[85]<=5 else "unknown"
        else:
            return
        active.update(result=result,delay=frame-active["frame"],
                      lag=(frame-1)//4-(active["frame"]-1)//4)
        active=None

    diag,losses=inspect((path.parent,path.name,g,moves),observe,q_observer,life_penalty=life_penalty)
    row=dict(run=run,dataset=source,kind=g["kind"],seed=g["seed"],kills=g["kills"],
             ground=int(diag["ground"]),markers=sum(x["marker"] for x in losses),
             nearby=sum(x["nearby"] for x in losses),losses=len(losses),
             instructions=sum(moves.count(c) for c in "145"),launches=len(shots),
             longest_gap=max(max_gap,round(g["seconds"]*60)-last_score)/60,
             mc_error=diag["mc_abs_error"],scoring=g["events"])
    if q_observer is not None:
        row["first_hit"]=next(((x["frame"]-128)/60 for x in losses if x["nearby"]),None)
    return row,shots


def analyze(progress,pool,study):
    WORK,RESULT,ALL,folder=study.WORK,study.RESULT,study.ALL,study.folder
    independent=read(RESULT/"independent.json")
    actions=read(WORK/"independent_moves.json")
    games=[]
    for run in ALL:
        rows=read(folder(run)/"games.json")
        moves=read(folder(run,True)/"moves.json",[None]*len(rows))
        jobs=[(run,"formal",g,m) for g,m in zip(rows,moves,strict=True)
              if g["kind"]!="V" and g["step"]==STEPS]
        jobs.extend((run,"independent",g,m) for g,m in zip(independent,actions,strict=True) if g["run"]==run)
        assert len(jobs)==330
        progress.stage(run,"事後分析　フレーム別発射・被弾候補・収益検算",len(jobs))
        games.extend(progress.batch(pool,diagnose,[(*j,folder(run)) for j in jobs]))
    save(WORK/"shots.json",games)


def describe(part):
    shots=[s for g,ss in part for s in ss]
    hits=[s for s in shots if s["result"]=="hit"]
    def avg(key,subset=shots):
        arr=[s[key] for s in subset if s[key] is not None]
        return mean(arr) if arr else None
    out={k:sum(g[k] for g,ss in part) for k in ("instructions","launches","kills","nearby","markers","ground","losses")}
    out.update({k:sum(s["result"]==k for s in shots) for k in ("hit","wall","miss","bonus","unknown")})
    out.update(n=len(part),longest_gap=mean(g["longest_gap"] for g,ss in part),
               accuracy=len(hits)/len(shots) if shots else None,
               miss_rate=out["miss"]/len(shots) if shots else None,
               command_frames=avg("command"),interval_frames=avg("interval"),
               kill_frames=avg("delay",hits),kill_med=median(s["delay"] for s in hits) if hits else None,
               wall_frames=avg("delay",[s for s in shots if s["result"]=="wall"]),
               mc_error_max=max(g["mc_error"] for g,ss in part))
    if hits:
        out.update({k+"_retained":mean(v**s["lag"] for s in hits) for k,v in GAMMAS.items()})
    return out
