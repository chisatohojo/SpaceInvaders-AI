"""Post-training serial audits. Rebuild R0 training metrics from its read-only action logs."""
from functools import partial
import gc
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from phase1.settings import Config
from phase1.env import CODES
from phase20.common import read,save
from phase27.verify import audit
from phase27.traces import training
from phase28 import RUNS as LEGACY, WORK as PREVIOUS
from . import ALL, RUNS, RESULT, WORK, OLD, LIMIT, MARKS, condition, cost, folder, digest
from .evaluate import metadata, preserve, STAGES


def reconstruct(g):
    from agent import game
    e=game(g["seed"],skip=4)
    codes=tuple(map(int,CODES["A2"]))
    t=e.getEpisodeFrameNumber()
    before=e.lives()
    kills=score=late=clears=lost=0
    stage=1
    left=int(e.getRAM()[17])
    raw=0.
    for j,a in enumerate(g["actions"]):
        late+=int(stage==2 and 1<=left<=6)
        delta=int(e.act(codes[a]))
        raw+=delta*.99**j
        score+=delta
        remain=int(e.getRAM()[17])
        clears+=int(left>0 and not remain)
        stage+=int(not left and remain>0)
        left=remain
        kills=clears*36+(36-left if left else 0)
        lost+=max(0,before-e.lives())
        before=e.lives()
    assert (e.getEpisodeFrameNumber()-t,score,kills,stage,clears)==(
        round(g["seconds"]*60),g["score"],g["kills"],g["stage"],g["clears"])
    return dict(seed=g["seed"],decisions=len(g["actions"]),losses=lost,late2=late,penalty=0,
                reward_sum=score,discounted=raw,raw_discounted=raw,reached_late2=int(kills>=66))


def historical(p):
    with get_context("spawn").Pool(6) as pool:
        for i,old in enumerate(LEGACY):
            run="R0-"+old[-2:]
            path=RESULT/run/"training_detail.json"
            jobs=list(training({old:LEGACY[old]},PREVIOUS,OLD))
            p.stage(STAGES-6+i,STAGES,run,"対照の学習行動列を再生・第2面の判断数を検算",len(jobs))
            supplement=p.batch(pool,reconstruct,jobs)
            preserve(path,supplement,False)


def verify(p):
    from .learner import Learner
    from .__main__ import match
    restored=[]
    p.stage(0,3,"復元","完全保存と96環境の照合",len(RUNS))
    for run,seed in RUNS.items():
        row=audit(run,seed,work=WORK,result=RESULT,
                  learner=partial(Learner,experiment=condition(run)),
                  env_config=Config(reward="R2",life_penalty=cost(run)))
        done=read(RESULT/run/"done.json")
        assert all(row[k]==done[k] for k in ("actions_sha256","checkpoint_sha256","confirmed","pending"))
        match(run,RESULT,[0,10000])
        row["models"]=len(list((RESULT/run).glob("*.npz")))
        assert row["models"]==53
        restored.append(row)
        gc.collect()
        p.tick(len(restored))
    totals={}
    p.stage(1,3,"全評価","軽量モデル・試合別報酬と行動列の照合",len(ALL))
    for i,run in enumerate(ALL,1):
        home=RESULT/run
        assert {str(s):metadata(run,s) for s in MARKS}==read(home/"selection.json")["sha256"]
        steps=0
        for g,m in zip(read(home/"games.json"),read(WORK/run/"moves.json"),strict=True):
            assert len(m)==g["steps"] and sha256(m.encode()).hexdigest()==g["actions_sha256"]
            assert g["reward_sum"]==g["score"]-cost(run)*sum(x[2] for x in g["losses"])
            steps+=len(m)
        assert steps==read(RESULT/"audit.json")[run]["steps"]
        totals[run]=steps
        p.tick(i)
    ledger=read(WORK/"prior.json")
    assert digest(WORK/"prior.json")==read(RESULT/"seeds.json")["ledger_sha256"]
    p.stage(2,3,"旧資産","実験開始前の全ファイルとSHA-256照合",len(ledger))
    for i,(path,h) in enumerate(ledger.items(),1):
        if digest(Path(path))!=h:
            raise ValueError("Original asset mismatch "+path)
        p.tick(i)
    record=dict(restored=restored,prior_hashes_matched=len(ledger),evaluation_steps=totals,
                lanes=sum(r["reconstructed_lanes"] for r in restored),
                light_models=sum(r["models"] for r in restored))
    preserve(RESULT/"restart_audit.json",record,False)
    print(record["lanes"],len(ledger),sum(totals.values()),flush=True)
