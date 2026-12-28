"""Two passes on untouched game seeds, then policy-specific rollouts from matched ALE states."""
from hashlib import sha256
from multiprocessing import get_context
from time import perf_counter
import pickle
import numpy as np

from agent import game
from phase1.env import CODES
from phase20.__main__ import exclusive
from phase20.common import LOSSES, Progress, STEPS, read, save, atomic
from phase20.evaluate import episode,weights,qvalues
from phase21.audit import audit
from . import RUNS,WORK,RESULT,STATUS,INDEPENDENT

ACTIONS=tuple(map(int,CODES["A2"]))


def independent(job):
    run,kind,seed=job
    g=episode((RESULT/run/"1000000.npz",STEPS,kind,seed,"R0"))
    assert g["loss_id"]==run.split("-")[1]
    return dict(g,run=run,actions_sha256=sha256(g.pop("moves").encode()).hexdigest())


def capture(seed):
    e=game(seed)
    rng=np.random.default_rng(seed)
    prefix=rng.integers(6,size=(1+seed%4)*60).tolist()
    for i,a in enumerate(prefix):
        e.act(ACTIONS[a])
        if e.game_over():
            return capture_short(seed,prefix[:i])
    return snapshot(e,seed,prefix)


def capture_short(seed,prefix):
    e=game(seed)
    for a in prefix:
        e.act(ACTIONS[a])
    return snapshot(e,seed,prefix)


def snapshot(e,seed,prefix):
    state=pickle.dumps(e.cloneSystemState())
    ram=e.getRAM().copy()
    d=dict(seed=seed,prefix=prefix,ram=ram.tolist(),state=state)
    fresh=reconstruct(d)
    for a in ACTIONS:
        if e.game_over():
            break
        assert e.act(a)==fresh.act(a)
        assert np.array_equal(e.getRAM(),fresh.getRAM())
    return d


def reconstruct(d,history=None):
    # A bare restoreSystemState can change the next sticky action. Replay
    # the complete prefix on a fresh ALE, then check the saved state bytes.
    e=game(d["seed"])
    if history is not None:
        history.append(e.getRAM().copy())
    for a in d["prefix"]:
        e.act(ACTIONS[a])
        if history is not None:
            history.append(e.getRAM().copy())
    assert np.array_equal(e.getRAM(),d["ram"])
    assert pickle.dumps(e.cloneSystemState())==d["state"]
    return e


def rollout(job):
    from phase20.evaluate import gamma_of,discounted
    run,d,*paths=job
    path=paths[0] if paths else RESULT/run/"1000000.npz"
    net=weights(path)
    gamma=gamma_of(path)
    rewards=[]
    from collections import deque
    from phase20.evaluate import temporal_of
    from phase25.history import advance
    length,_=temporal_of(path)
    history=deque(maxlen=length)
    e=reconstruct(d,history)
    assert len(history)==length
    obs=np.concatenate(history).astype(np.float32)/255
    assert e.getEpisodeFrameNumber()==len(d["prefix"])*4
    value=score=0
    moves=[]
    for i in range(15000-len(d["prefix"])):
        q=qvalues(net,obs)
        a=int(q.argmax())
        if not i:
            initial=float(q[a])
        moves.append(a)
        delta=int(e.act(ACTIONS[a]))
        score+=delta
        rewards.append(delta)
        value+=gamma**i*delta
        if e.game_over():
            break
        obs=advance(obs,e.getRAM().astype(np.float32)/255)
    assert np.isclose(value,list(discounted(rewards,gamma))[-1],rtol=1e-12,atol=1e-12)
    return dict(run=run,seed=d["seed"],prefix=len(d["prefix"]),steps=len(moves),q=initial,
                mc=value,score=score,truncated=not e.game_over(),actions_sha256=sha256(bytes(moves)).hexdigest())


class ProgressReport:
    def __init__(self,runs):
        self.p=Progress(STATUS,observation="O1",work=WORK)
        self.p.data.update(analysis=True,units=3*len(runs)+2,step=STEPS,total=len(runs)*STEPS,
                           states={r:"完了" if r in runs else "非有限値" for r in RUNS})
        self.index=-1
        self.start=perf_counter()

    def stage(self,run,label,n):
        self.index+=1
        self.t0=perf_counter()
        lid=run.split("-")[1] if run in RUNS else None
        h=read(RESULT/run/"history.json",[{}])[-1]
        d={k:h.get(k) for k in ("speed","mean_score","high","kills","clear","mae","clip_rate",
                                "epsilon","grad_norm","loss","q")}
        self.p.write(force=True,run=run,task=label,unit_done=0,unit_total=n,index=self.index,
                     seed=RUNS.get(run),loss_id=lid or "",beta=LOSSES.get(lid,{}).get("beta"),
                     run_elapsed=0,remaining=None,eta=None,**d)

    def tick(self,i):
        elapsed=perf_counter()-self.t0
        n=self.p.data["unit_total"]
        ratio=(self.index+i/n)/self.p.data["units"]
        self.p.write(force=i==n,unit_done=i,run_elapsed=elapsed,remaining=elapsed*(n-i)/i,
                     eta=(perf_counter()-self.start)*(1/ratio-1))

    def batch(self,pool,fn,jobs):
        out=[]
        for i,r in enumerate(pool.imap(fn,jobs),1):
            out.append(r)
            self.tick(i)
        return out


def main():
    from .analysis import report
    runs=[r for r in RUNS if (RESULT/r/"done.json").exists()]
    p=ProgressReport(runs)
    try:
        audit(max(WORK.glob("review-*")),runs,WORK,RESULT)
        with get_context("spawn").Pool(6) as pool:
            for attempt in range(2):
                rows=[]
                for run in runs:
                    jobs=[(run,k,s) for k in "SL" for s in INDEPENDENT[k]]
                    p.stage(run,"独立評価の再現確認" if attempt else "独立評価 S・L",len(jobs))
                    rows.extend(p.batch(pool,independent,jobs))
                if attempt:
                    assert first==rows
                else:
                    first=rows
            save(RESULT/"independent.json",rows)
            save(RESULT/"independent_audit.json",dict(games=len(rows),actions=sum(r["steps"] for r in rows),
                 seeds=len(set(r["seed"] for r in rows)),matching_passes=2))
            p.stage("共通状態","事後分析　ALE状態の保存と復元検証",100)
            states=p.batch(pool,capture,range(43300000,43300100))
            # Raw emulator state is kept local. Seed + prefix reproduce it on a checkout.
            atomic(WORK/"states.pkl",lambda f:pickle.dump(states,f))
            save(RESULT/"states.json",[{k:v for k,v in d.items() if k!="state"} for d in states])
            matched=[]
            for run in runs:
                p.stage(run,"事後分析　共通状態から個別方策で継続",len(states))
                matched.extend(p.batch(pool,rollout,[(run,d) for d in states]))
            save(RESULT/"matched.json",matched)
        p.stage("集計","事後分析　価値推定・再現性・リプレイ",4)
        report(p)
        p.p.write(force=True,state="完了",task="独立評価・事後分析完了",remaining=0,eta=0)
    except BaseException:
        p.p.write(force=True,state="異常終了",task="事後分析でエラー")
        raise


if __name__=="__main__":
    with exclusive(WORK):
        main()
