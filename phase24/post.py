"""Re-evaluate all nine greedy policies on identical new seeds and matched states."""
from hashlib import sha256
from multiprocessing import get_context
from time import perf_counter
import pickle

from phase20.__main__ import exclusive
from phase20.common import Progress, STEPS, read, save
from phase20.evaluate import episode, gamma_of
from phase21.audit import audit
from phase23 import WORK as PREVIOUS, RESULT as SOURCE
from phase23.post import ProgressReport, capture_short, reconstruct, rollout
from . import ALL, RUNS, WORK, RESULT, STATUS, INDEPENDENT, discount, folder


class Report(ProgressReport):
    def __init__(self):
        self.p=Progress(STATUS,work=WORK)
        self.p.data.update(analysis=True,units=4*len(ALL)+2,step=STEPS,total=len(RUNS)*STEPS,
                           states=dict.fromkeys(RUNS,"完了"))
        self.index=-1
        self.start=perf_counter()

    def stage(self,run,label,n):
        self.index+=1
        self.t0=perf_counter()
        h=read(folder(run)/"history.json")[-1] if run in ALL else {}
        d={k:h.get(k) for k in ("speed","mean_score","high","kills","clear","mae","clip_rate",
                                "epsilon","stage","loss","q")}
        self.p.write(force=True,run=run,task=label,unit_done=0,unit_total=n,index=self.index,
                     seed=ALL.get(run),gamma=discount(run) if run in ALL else None,
                     run_elapsed=0,remaining=None,eta=None,**d)


def independent(job):
    run,kind,seed=job
    path=folder(run)/"1000000.npz"
    assert gamma_of(path)==discount(run)
    g=episode((path,STEPS,kind,seed,"R0"))
    assert g["loss_id"]=="L0"
    return dict(g,run=run,gamma=discount(run),actions_sha256=sha256(g["moves"].encode()).hexdigest())


def restore(d):
    state=capture_short(d["seed"],d["prefix"])
    assert all(state[k]==v for k,v in d.items())
    reconstruct(state)
    return state


def main():
    p=Report()
    try:
        audit(max(WORK.glob("review-*")),RUNS,WORK,RESULT)
        with get_context("spawn").Pool(6) as pool:
            for attempt in range(2):
                rows=[]
                for run in ALL:
                    jobs=[(run,k,s) for k in "SL" for s in INDEPENDENT[k]]
                    p.stage(run,"独立評価の再現確認" if attempt else "独立評価 S・L",len(jobs))
                    rows.extend(p.batch(pool,independent,jobs))
                if attempt:
                    assert first==rows
                else:
                    first=rows
            save(WORK/"independent_moves.json",[r.pop("moves") for r in rows])
            save(RESULT/"independent.json",rows)
            save(RESULT/"independent_audit.json",dict(games=len(rows),actions=sum(r["steps"] for r in rows),
                 seeds=len(set(r["seed"] for r in rows)),matching_passes=2))
            p.stage("共通状態","事後分析　Phase 2.3 の状態を復元",100)
            states=p.batch(pool,restore,read(SOURCE/"states.json"))
            local=PREVIOUS/"states.pkl"
            if local.exists():
                with local.open("rb") as f:
                    assert states==pickle.load(f)
            assert len(states)==100
            save(RESULT/"states_audit.json",dict(source=str(SOURCE/"states.json"),local_match=local.exists(),
                 hashes=[sha256(d["state"]).hexdigest() for d in states]))
            matched=[]
            for run in ALL:
                path=folder(run)/"1000000.npz"
                p.stage(run,"事後分析　共通状態から個別方策で継続",len(states))
                matched.extend(dict(r,gamma=discount(run)) for r in
                               p.batch(pool,rollout,[(run,d,path) for d in states]))
            save(RESULT/"matched.json",matched)
            from .shots import analyze
            analyze(p,pool)
        from .analysis import report
        p.stage("集計","事後分析　価値推定・再現性・リプレイ",4)
        report(p)
        p.p.write(force=True,state="完了",task="独立評価・事後分析完了",remaining=0,eta=0)
    except BaseException:
        p.p.write(force=True,state="異常終了",task="事後分析でエラー")
        raise


if __name__=="__main__":
    with exclusive(WORK):
        main()
