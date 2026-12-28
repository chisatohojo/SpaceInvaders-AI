"""Freeze all checkpoint choices before independent games. Keep frame replay out of training."""
from hashlib import sha256
from multiprocessing import get_context
from time import perf_counter
import numpy as np

from phase20.__main__ import exclusive
from phase20.common import Progress,STEPS,read,save
from phase20.evaluate import episode
from phase21.audit import audit
from phase23.post import ProgressReport
from phase24.shots import diagnose
from . import ALL,RUNS,STATUS,WORK,RESULT,INDEPENDENT,folder,label,rate,SCHEDULES
from .audit import select,audit_training


class Report(ProgressReport):
    def __init__(self,units):
        self.p=Progress(STATUS,work=WORK)
        self.p.data.update(analysis=True,units=units,step=STEPS,total=len(RUNS)*STEPS,
                           states=dict.fromkeys(RUNS,"完了"))
        self.index=-1
        self.start=perf_counter()

    def stage(self,run,task,n,step=STEPS):
        self.index+=1
        self.t0=perf_counter()
        h=read(folder(run)/"history.json",[{}])[-1] if run in ALL else {}
        code=label(run) if run in ALL and label(run) in SCHEDULES else "LR0" if run in ALL else None
        fields={k:h.get(k) for k in ("speed","mean_score","high","kills","clear","stage","q",
                                     "mae","clip_rate","grad_norm")}
        self.p.write(force=True,run=run,task=task,unit_done=0,unit_total=n,index=self.index,
                     seed=ALL.get(run),lr_id=code,lr=rate(SCHEDULES[code],step) if code else None,
                     run_elapsed=0,remaining=None,eta=None,**fields)


def independent(job):
    run,step,kind,seed=job
    g=episode((folder(run)/f"{step:07d}.npz",step,kind,seed,"R0"))
    return dict(g,run=run,actions_sha256=sha256(g["moves"].encode()).hexdigest())


def frame_job(job):
    run,ds,g,moves=job
    q=[]
    row,shots=diagnose((run,ds,g,moves,folder(run)),q.append if ds=="validation" else None)
    row.update(step=g["step"],score=g["score"],seconds=g["seconds"],steps=g["steps"],
               counts=g["counts"],edge=g["left"]+g["right"],q=g["q"])
    if q:
        q=np.asarray(q,dtype=float)
        order=np.sort(q,axis=1)
        row.update(action_q=q.mean(axis=0).tolist(),margin=float((order[:,-1]-order[:,-2]).mean()),
                   spread=float((order[:,-1]-order[:,0]).mean()))
    row["bins"]=[]
    for lo,hi in [(0,36),(19,36),(7,18),(1,6)]:
        sub=[s for s in shots if lo<=s["remaining"]<=hi]
        hits=[s["delay"] for s in sub if s["result"]=="hit"]
        row["bins"].append(dict(lo=lo,hi=hi,launches=len(sub),hits=len(hits),frames=sum(hits),
                          wall=sum(s["result"]=="wall" for s in sub),miss=sum(s["result"]=="miss" for s in sub)))
    assert row["bins"][0]["launches"]==len(shots)
    return row


def main():
    chosen={r:select(r) for r in ALL}
    paths=[(r,s) for r,d in chosen.items() for s in dict.fromkeys([d["Final"],d["Best"]])]
    p=Report(2*len(paths)+len(ALL)+2)
    try:
        p.stage("照合","学習記録と再評価を照合",1)
        audit(max(WORK.glob("review-*")),RUNS,WORK,RESULT)
        audit_training()
        save(RESULT/"selection.json",chosen)
        p.tick(1)
        with get_context("spawn").Pool(6) as pool:
            rows=[]
            for repeat in (False,True):
                for run,step in paths:
                    tag="Final" if step==STEPS else "Best"
                    jobs=[(run,step,k,s) for k in "SL" for s in INDEPENDENT[k]]
                    task="再現確認" if repeat else "独立評価"
                    p.stage(run,f"{task} S・L　{tag}　{step:,}手",len(jobs),step)
                    games=p.batch(pool,independent,jobs)
                    if repeat:
                        assert games==[g for g in rows if g["run"]==run and g["step"]==step]
                    else:
                        rows.extend(games)
            save(WORK/"independent_moves.json",[r["moves"] for r in rows])
            save(RESULT/"independent.json",[{k:v for k,v in g.items() if k!="moves"} for g in rows])
            save(RESULT/"independent_audit.json",dict(models=len(paths),games=len(rows),
                 actions=sum(g["steps"] for g in rows),seeds=len(set(r["seed"] for r in rows)),matching_passes=2))
            for run in ALL:
                games=read(folder(run)/"games.json")
                moves=read(folder(run,True)/"moves.json",[None]*len(games))
                jobs=[(run,"formal" if g["kind"]!="V" else "validation",g,m)
                      for g,m in zip(games,moves,strict=True) if g["kind"]!="V" or label(run) in SCHEDULES]
                jobs.extend((run,"independent",g,g["moves"]) for g in rows if g["run"]==run)
                p.stage(run,"事後分析　発射・被弾・行動価値の照合",len(jobs))
                save(WORK/run/"frames.json",p.batch(pool,frame_job,jobs))
        from .analysis import report
        p.stage("集計","事後分析　安定性・更新量・リプレイ",4)
        report(p)
        p.p.write(force=True,state="完了",task="独立評価・事後分析完了",remaining=0,eta=0)
    except BaseException:
        p.p.write(force=True,state="異常終了",task="事後分析でエラー")
        raise


if __name__=="__main__":
    with exclusive(WORK):
        main()
