"""Independent Final evaluation and matched, post-hoc checks. Never selects a model."""
from collections import Counter
from hashlib import sha256
import csv
import json
from math import isclose
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from phase1.env import Invaders
from phase1.settings import Config, PROTOCOLS
from phase20 import common as old
from phase20.__main__ import exclusive
from phase20.common import STEPS, Progress, read, save
from phase20.evaluate import episode, weights, qvalues, reward_of
from phase21.audit import audit
from . import WORK,RESULT,STATUS,RUNS,INDEPENDENT

REWARDS=old.REWARD_SETTINGS["reward"]
MODELS=[*old.RUNS,*RUNS]
FINAL=[run for run in MODELS if run.startswith("D1")]


def folder(run):
    return (RESULT if run in RUNS else old.RESULT)/run


def independent(job):
    run,kind,seed=job
    model=folder(run)/"1000000.npz"
    row=episode((model,STEPS,kind,seed,REWARDS.get(run,"R0")))
    moves=row.pop("moves")
    return dict(row,run=run,actions_sha256=sha256(moves.encode()).hexdigest())


def archived(run):
    if run.startswith("B"):
        with ZipFile("research/evaluation/replays.zip") as z,open("research/evaluation/games.csv") as f:
            for r in csv.DictReader(f):
                if r["model"]!=run:
                    continue
                kind=r["protocol"]
                d=json.loads(z.read(f'replays/{kind}-{run}-{r["seed"]}.json'))
                row={k:int(r[k]) for k in ("seed","score","kills","stage","clears","perfect_first","lives","steps")}
                row.update(kind=kind,reason=r["reason"],seconds=float(r["seconds"]),step=0)
                yield run,row,d["actions"]
        return
    work=WORK if run in RUNS else old.ROOT
    games=read(folder(run)/"games.json")
    for row,moves in zip(games,read(work/run/"moves.json",[None]*len(games)),strict=True):
        if row["kind"]!="V":
            yield run,row,moves


def verify(job):
    run,row,moves=job
    scheme=REWARDS.get(run,"R0")
    path=folder(run)/f'{row["step"]:07d}.npz'
    from phase20.evaluate import gamma_of
    gamma=old.DEFAULT_GAMMA if run.startswith("B") else gamma_of(path)
    net=None
    if not run.startswith("B"):
        assert reward_of(path)==scheme
        net=weights(path)
        if moves is None:
            moves=episode((path,row["step"],row["kind"],row["seed"]))["moves"]
    env=Invaders(Config(reward=scheme,**PROTOCOLS[row["kind"]]))
    obs,_=env.reset(seed=row["seed"])
    rewards,values=[],[]
    left=right=0
    points=Counter()
    for a in map(int,moves):
        left+=int(env.ram[28]==35)
        right+=int(env.ram[28]==117)
        if net:
            q=qvalues(net,obs)
            assert a==int(q.argmax())
            values.append(float(q[a]))
        before=env.kills
        obs,r,_,_,info=env.step(a)
        delta=info["raw_reward"]
        assert delta>=0 and r=={"R0":delta,"R1":int(delta>0),"R3":delta/16}[scheme]
        if delta:
            points[("kill" if env.kills>before else "other",delta)]+=1
        rewards.append(r)
    assert env.done
    for key in ("score","kills","lives","clears","stage","steps","reason"):
        assert row[key]==getattr(env,key),(run,row,key)
    assert row["seconds"]==env.frames/60
    env.close()
    counts=np.bincount(list(map(int,moves)),minlength=6).tolist()
    mc=sum(r*(1-gamma**i)/(1-gamma) for i,r in enumerate(rewards,1))/len(rewards)
    stats=dict(left=left,right=right,counts=counts,events=sum(points.values()),
               kill_points=sum(d*v for (k,d),v in points.items() if k=="kill"),
               other_points=sum(d*v for (k,d),v in points.items() if k=="other"),
               reward_sum=sum(rewards),reward=scheme)
    assert stats["kill_points"]+stats["other_points"]==row["score"]
    for k in stats.keys() & row.keys():
        assert stats[k]==row[k]
    if net:
        assert isclose(row["q"],sum(values)/len(values),abs_tol=1e-9)
        assert isclose(row["mc"],mc,abs_tol=1e-9)
        # Frozen-policy TD at evaluation, different from the update batches.
        td=np.asarray(rewards)+gamma*np.array(values[1:]+[0.])-values
        if row["reason"]!="game_over":
            td=td[:-1]
        scored=np.asarray(rewards[:len(td)])>0
        stats.update(post_n=len(td),post_linear=int((abs(td)>1).sum()),
                     post_scored=int(scored.sum()),post_scored_linear=int((abs(td[scored])>1).sum()),
                     mc_error=abs(row["mc"]-mc))
    else:
        stats.update(q=None,mc=mc)
    stats["points"]={f"{k}_{delta}":n for (k,delta),n in points.items()}
    return dict(row,run=run,**stats)


class Reporter:
    def __init__(self,units):
        self.units=units
        self.p=Progress(STATUS,observation="O1",work=WORK)
        self.p.data.update(analysis=True,units=units,step=STEPS,total=6*STEPS,
                           states=dict.fromkeys(RUNS,"完了"))
        self.index=-1
        self.started=perf_counter()

    def start(self,run,task,n):
        self.index+=1
        self.t0=perf_counter()
        stats=read(folder(run)/"history.json",[{}])[-1]
        metrics={k:stats.get(k) for k in ("mean_score","high","kills","clear","q","loss",
                 "speed","epsilon","mean_reward","mae","linear_rate","updates")}
        self.p.write(force=True,task=task,run=run,index=self.index,unit_done=0,unit_total=n,
                     reward=REWARDS.get(run,"R0"),seed=RUNS.get(run,old.RUNS.get(run)),
                     remaining=None,eta=None,run_elapsed=0,**metrics)

    def tick(self,i):
        elapsed=perf_counter()-self.t0
        n=self.p.data["unit_total"]
        ratio=(self.index+i/n)/self.units
        self.p.write(force=i==n,unit_done=i,run_elapsed=elapsed,remaining=elapsed*(n-i)/i,
                     eta=(perf_counter()-self.started)*(1/ratio-1))

    def finish(self):
        assert self.index+1==self.units
        self.p.write(force=True,state="完了",task="事後分析・照合完了",remaining=0,eta=0)


def main():
    from .analysis import report
    progress=Reporter(2*len(FINAL)+len(MODELS)+5+1)
    try:
        review=max(WORK.glob("review-*"))
        audit(review,RUNS,WORK,RESULT)
        with get_context("spawn").Pool(6) as pool:
            independent_rows=[]
            for attempt in range(2):
                rows=[]
                for run in FINAL:
                    jobs=[(run,k,s) for k in "SL" for s in INDEPENDENT[k]]
                    progress.start(run,"独立評価" if not attempt else "独立評価の再現確認",len(jobs))
                    for i,row in enumerate(pool.imap(independent,jobs),1):
                        rows.append(row)
                        progress.tick(i)
                if attempt:
                    assert rows==independent_rows
                else:
                    independent_rows=rows
            assert len(rows)==1170
            save(RESULT/"independent.json",rows)
            save(RESULT/"independent_audit.json",dict(games=len(rows),actions=sum(r["steps"] for r in rows),
                 matching_passes=2,distinct_seeds=len(set(r["seed"] for r in rows))))
            official=[]
            for run in MODELS+[f"B{i}" for i in range(5)]:
                jobs=list(archived(run))
                progress.start(run,"事後分析　得点・行動・割引収益の照合",len(jobs))
                for i,row in enumerate(pool.imap(verify,jobs),1):
                    official.append(row)
                    progress.tick(i)
        save(RESULT/"verified.json",official)
        progress.start("集計","事後分析　比較表・図・リプレイ",4)
        report(official,independent_rows,progress)
        progress.finish()
    except BaseException:
        progress.p.write(force=True,state="異常終了",task="事後分析でエラー")
        raise


if __name__=="__main__":
    with exclusive(WORK):
        main()
