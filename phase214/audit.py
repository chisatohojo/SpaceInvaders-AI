"""Post-training serial audits. Reuse the verified O1 replay reconstruction."""
from functools import partial
import gc
from hashlib import sha256
from pathlib import Path
from phase20.common import read,save
from phase27.verify import audit
from phase28 import RUNS as LEGACY
from . import ALL, RUNS, RESULT, WORK, OLD, LIMIT, MARKS, condition, digest
from .evaluate import metadata, preserve, STAGES


def historical(p):
    for i,old in enumerate(LEGACY):
        run="O1-"+old[-2:]
        p.stage(STAGES-6+i,STAGES,run,"前回検算した対照の学習記録を照合",1)
        data=read(Path("research/phase213")/("R0-"+old[-2:])/"training_detail.json")
        assert [g["seed"] for g in data]==[g["seed"] for g in read(OLD/old/"episodes.json")]
        preserve(RESULT/run/"training_detail.json",data,False)
        p.tick(1)


def verify(p):
    from .learner import Learner
    from .__main__ import match
    restored=[]
    p.stage(0,3,"復元","完全保存と96環境の照合",len(RUNS))
    for run,seed in RUNS.items():
        row=audit(run,seed,work=WORK,result=RESULT,
                  learner=partial(Learner,experiment=condition(run)))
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
            assert g["reward_sum"]==g["score"]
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
