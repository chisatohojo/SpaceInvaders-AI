"""Verify the six final checkpoints, archived models, environment prefixes and prior assets."""
from functools import partial
from hashlib import sha256
from pathlib import Path
import numpy as np
from phase27.verify import audit
from phase20.common import read,save
from phase20.evaluate import weights
from . import ALL,RUNS,WORK,RESULT,digest,model
from .learner import Learner
from .progress import Progress


def main():
    p=Progress(True,formal=True)
    p.data["states"]=dict.fromkeys(RUNS,"完了")
    try:
        verify(p)
    except (InterruptedError,MemoryError,KeyboardInterrupt):
        p.write(force=True,state="中断",task="追加監査を安全停止　再開時は verify を再実行")
        raise
    except Exception:
        p.write(force=True,state="異常終了",task="追加監査の照合エラー")
        raise


def verify(p):
    rows=[]
    p.stage(0,3,"完全復元","重み・Adam・全環境を照合",len(RUNS))
    for run,seed in RUNS.items():
        item=audit(run,seed,work=WORK,result=RESULT,learner=partial(Learner,replay_id=run[3:5]))
        done=read(RESULT/run/"done.json")
        for key in ("checkpoint_sha256","actions_sha256"):
            assert item[key]==done[key]
        for step in (0,10000):
            for x,y in zip(weights(model(run,step)),weights(model(run.replace(run[3:5],"E0"),step)),strict=True):
                assert all(np.array_equal(a,b) for a,b in zip(x,y,strict=True))
        rows.append(dict(item,initial_matches_uniform=True))
        import gc
        gc.collect()
        p.tick(len(rows))
    p.stage(1,3,"行動列","全評価のハッシュと記録を確認",len(ALL))
    audits=read(RESULT/"audit.json")
    for i,run in enumerate(ALL):
        for a,b in (("games","moves"),("plus","plus_moves")):
            games=read(RESULT/run/(a+".json"))
            for g,m in zip(games,read(WORK/run/(b+".json")),strict=True):
                assert sha256(m.encode()).hexdigest()==g["actions_sha256"] and len(m)==g["steps"]
        p.tick(i+1)
    before=read(WORK/"prior.json")
    p.stage(2,3,"保護確認","既存資産の SHA-256 を照合",len(before))
    for i,(name,sha) in enumerate(before.items(),1):
        if digest(Path(name))!=sha:
            raise RuntimeError("Prior asset mismatch "+name)
        p.tick(i)
    data=dict(runs=rows,prior_hashes_matched=len(before),seed_scan=read(WORK/"seeds.json"),
              **{k:sum(a[k] for a in audits.values()) for k in ("old_games","repeated_games","plus_games",
                "actions","plus_actions","formal","independent","validation")},
              mc_max_error=max(a["mc_max_error"] for a in audits.values()))
    save(RESULT/"restart_audit.json",data)
    p.write(force=True,state="完了",task="全モデル・行動列・既存資産の照合完了",eta=0,remaining=0)
    print({k:v for k,v in data.items() if k!="runs"})


if __name__=="__main__":
    main()
