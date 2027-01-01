"""Post-hoc analysis only. Replay the stored Final actions at single-frame resolution."""
from collections import Counter, deque
from multiprocessing import get_context
from statistics import mean, median
import math
import numpy as np

from agent import game
from phase1.env import CODES, structured
from phase20 import common as old
from phase20.analysis import table
from phase20.evaluate import episode, weights, qvalues
from phase20.common import STEPS, read, save
from . import WORK, RESULT, RUNS


def jobs():
    for work, root, runs in [(old.ROOT,old.RESULT,old.RUNS), (WORK,RESULT,RUNS)]:
        for run in runs:
            games=read(root/run/"games.json")
            moves=read(work/run/"moves.json",[None]*len(games))
            for g,m in zip(games,moves,strict=True):
                if g["step"]==STEPS and g["kind"]!="V":
                    yield root,run,g,m


def inspect(job, observer=None, q_observer=None, *, life_penalty=None):
    root,run,g,moves=job
    model=root/run/f'{g.get("step",STEPS):07d}.npz'
    if moves is None:
        fresh=episode((model,g.get("step",STEPS),g["kind"],g["seed"]))
        moves=fresh.pop("moves")
        assert fresh==g
    e=game(g["seed"],skip=1)
    codes=tuple(map(int,CODES["A2"]))
    assert len(moves)==g["steps"]
    assert np.bincount(list(map(int,moves)),minlength=6).tolist()==g["counts"]
    key=dict(run=run,condition=run[:2]+("-O2" if "-O2-" in run else "-O1"),kind=g["kind"],seed=g["seed"])
    r=e.getRAM().tolist()
    start=e.getEpisodeFrameNumber()
    lives=e.lives()
    history=deque([r],maxlen=130)
    from phase20.evaluate import gamma_of
    gamma=gamma_of(model)
    if life_penalty is not None:
        from phase20.evaluate import penalty_of,reward_of
        if penalty_of(model)!=life_penalty or reward_of(model)!=g["reward"]:
            raise ValueError("Invalid return definition")
    net=weights(model)
    from phase25.history import initial,advance
    stack=None
    values,rewards=[],[]
    frame=score=streak=longest=clears=left=right=0
    returns=0.
    losses=[]
    last_enemy=None
    elapsed=None
    for step,action in enumerate(moves,1):
        ram=np.asarray(r,dtype=np.uint8)
        obs=(structured(ram,lives,1+clears-int(not r[17])) if "-O2-" in run
             else ram.astype(np.float32)/255.)
        if net[0][0].shape[1] in (512,656):
            stack=initial(obs,4) if stack is None else advance(stack,obs)
            obs=stack
        q=qvalues(net,obs,g.get("dataset")=="ablation")
        if hasattr(q_observer,"decision"):
            q_observer.decision(net,obs,q,frame)
        if q_observer is not None:
            q_observer(q)
            if hasattr(q_observer,"observe"):
                q_observer.observe(r,clears,lives)
        assert int(q.argmax())==int(action)
        values.append(float(q[int(action)]))
        left+=r[28]==35
        right+=r[28]==117
        start_lives=lives
        delta=0
        for _ in range(4):
            points=int(e.act(codes[int(action)]))
            delta+=points
            frame+=1
            streak=0 if action in "145" else streak+1
            longest=max(longest,streak)
            prev=r
            r=e.getRAM().tolist()
            if observer is not None:
                observer(frame,action,prev,r,points)
            if r[17]==1 and prev[17]>1:
                last_enemy=frame
            if r[17]==0 and prev[17]>0:
                if not clears and last_enemy is not None:
                    elapsed=(frame-last_enemy)/60
                clears+=1
            if e.lives()<lives:
                # Test the empirical 128-frame delay. A reset position alone
                # cannot identify where the player was hit.
                h=history[-128] if len(history)>=129 else None
                marker=bool(h and h[42]==4 and history[-129][42]!=4)
                nearby=marker and any(86<=h[y]<=94 and -1<=h[x]-h[28]<=11
                                      for x,y in [(83,81),(84,82)])
                losses.append(dict(**key,frame=frame,terminal=e.game_over(),lost=lives-e.lives(),
                                   remaining_at_loss=r[17],x_at_loss=r[28],drop=r[16],
                                   marker=marker,nearby=nearby,x=h[28] if marker else None,
                                   remaining=h[17] if marker else None,
                                   edge=h[28] in (35,117) if marker else None,
                                   x1=h[83] if marker else None,y1=h[81] if marker else None,
                                   x2=h[84] if marker else None,y2=h[82] if marker else None))
            history.append(r)
            lives=e.lives()
            if e.game_over():
                break
        score+=delta
        if life_penalty is not None:
            delta-=life_penalty*max(0,start_lives-lives)
        rewards.append(delta)
        returns+=delta*(1-gamma**step)/(1-gamma)
    if life_penalty is not None:
        assert sum(rewards)==g["reward_sum"]
    if hasattr(q_observer,"events"):
        q_observer.events(losses)
    assert e.getEpisodeFrameNumber()-start==frame==round(g["seconds"]*60)
    assert (left,right,clears,lives,score)==tuple(g[k] for k in ("left","right","clears","lives","score"))
    assert g["kills"]==36*clears+(36-r[17] if r[17] else 0)
    assert e.game_over()==(g["reason"]=="game_over")
    assert math.isclose(returns/g["steps"],g["mc"],abs_tol=1e-9)
    assert math.isclose(sum(values)/len(values),g["q"],abs_tol=1e-9)
    # Fixed-policy TD residual, excluding artificial boundaries. This is
    # not the historical gradient (the online and target nets evolve).
    td=np.array(rewards)+gamma*np.array(values[1:]+[0.])-values
    if not e.game_over():
        td=td[:-1]
    scoring=np.asarray(rewards[:len(td)])>0
    # Pixel diagnostic for terminal formation height. Do not assign a cause.
    y=np.where(e.getScreenRGB()[:195,:,0]==134)[0]
    depth=max((r[16]+9*i for i,mask in enumerate(r[23:17:-1]) if mask),default=-1)
    ground=bool(e.game_over() and depth>=76 and y.size and y.max()>=185)
    return dict(**key,reason=g["reason"],lives=lives,drop=r[16],remaining=r[17],
                depth=depth,red134_bottom=int(y.max()) if y.size else None,
                ground=ground,events=len(losses),
                td_n=len(td),scoring=int(scoring.sum()),td_sum=float(td.sum()),
                td_capped_sum=float(td.clip(-1,1).sum()),
                scoring_above_one=int((scoring & (td>1)).sum()),
                no_fire_max_s=longest/60,last_enemy_s=elapsed,seconds=g["seconds"],
                mc_abs_error=abs(returns/g["steps"]-g["mc"])),losses


def summarize(rows,events):
    groups=[]
    for cond,kind in sorted({(x["condition"],x["kind"]) for x in rows}):
        def subset(data):
            return [r for r in data if r["condition"]==cond and r["kind"]==kind]
        gs,ls=subset(rows),subset(events)
        marked=[r for r in ls if r["marker"]]
        ends=[r for r in gs if r["reason"]=="game_over"]
        times=[r["last_enemy_s"] for r in gs if r["last_enemy_s"] is not None]
        td_n=sum(r["td_n"] for r in gs)
        groups.append(dict(condition=cond,kind=kind,games=len(gs),gameover=len(ends),
                           td_n=td_n,scoring=sum(r["scoring"] for r in gs),
                           scoring_above_one=sum(r["scoring_above_one"] for r in gs),
                           mean_td=sum(r["td_sum"] for r in gs)/td_n,
                           mean_capped_td=sum(r["td_capped_sum"] for r in gs)/td_n,
                           ground=sum(r["ground"] for r in ends),
                           with_lives=sum(r["lives"]>0 for r in ends),
                           multi_loss=sum(r["lost"]>1 for r in ls),loss_events=len(ls),
                           lost=sum(r["lost"] for r in ls),markers=len(marked),
                           near=sum(r["nearby"] for r in ls),
                           near_per_min=sum(r["nearby"] for r in ls)*60/sum(g["seconds"] for g in gs),
                           edge=sum(r["edge"] for r in marked),
                           remaining_mean=mean(r["remaining"] for r in marked) if marked else None,
                           remaining_median=median(r["remaining"] for r in marked) if marked else None,
                           no_fire_mean_s=mean(r["no_fire_max_s"] for r in gs),
                           no_fire_max_s=max(r["no_fire_max_s"] for r in gs),
                           clears_timed=len(times),last_enemy_mean_s=mean(times) if times else None,
                           mc_abs_error_max=max(g["mc_abs_error"] for g in gs)))
    return groups


def main():
    rows,events=[],[]
    with get_context("spawn").Pool(6) as pool:
        for g,ls in pool.imap(inspect,jobs(),chunksize=4):
            rows.append(g)
            events.extend(ls)
    assert len(rows)==1560
    groups=summarize(rows,events)
    for name,data in [("diagnostics",rows),("loss_events",events),("loss_summary",groups)]:
        table(name,data,RESULT)
    dist=Counter((e["condition"],e["kind"],e["remaining"]) for e in events if e["marker"])
    table("remaining",[dict(condition=c,kind=k,remaining=r,count=dist[c,k,r])
                       for c,k,r in sorted(dist)],RESULT)
    save(RESULT/"loss_summary.json",groups)
    print(len(rows),len(events),sum(r["markers"] for r in groups),sum(r["near"] for r in groups))


if __name__=="__main__":
    main()
