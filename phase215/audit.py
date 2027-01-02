"""Independent arithmetic from per-game records, lane reconstruction and input provenance."""
from collections import Counter,defaultdict
from functools import partial
from hashlib import sha256
import csv
import gc
from pathlib import Path
from statistics import mean
from phase20.common import read,save
from phase27.verify import audit
from phase1.episodes import replay
from . import WORK,RESULT,RUNS,ALL,MARKS,LIMIT,condition,digest,PREVIOUS
from .evaluate import games,metadata,stream,roles
from .counter import branches
from .io import load


def inventory(p,stage=6):
    before=read(WORK/"prior.json")
    if digest(WORK/"prior.json")!=read(RESULT/"seeds.json")["ledger_sha256"]:
        raise ValueError("Prior ledger mismatch")
    p.stage(stage,7,"旧資産","既存資産・SHA-256照合",len(before),"audit")
    for i,(file,expected) in enumerate(before.items(),1):
        if digest(Path(file))!=expected:
            raise ValueError("Prior file changed: "+file)
        p.tick(i)
    code=read(WORK/"source_before.json")
    changed={path.replace(chr(92),"/"):dict(before=h,after=digest(Path(path)))
        for path,h in code.items() if digest(Path(path))!=h}
    if set(changed)-{"phase1/episodes.py","phase20/train.py","phase20/monitor.py","phase29/playback.py","phase29/watch.py"}:
        raise ValueError(list(changed))
    return dict(protected=len(before),prior_hashes_matched=len(before),sources=len(code),extended=changed)


def arithmetic(p):
    best=read(RESULT/"best.json")
    total=0
    moves=0
    details={}
    audits=0
    scores=list(load("scores"))
    p.stage(2,7,"全12ラン","モデル設定・集計・Best選定の独立検算",len(ALL),"audit")
    for j,r in enumerate(ALL,1):
        assert {str(s):metadata(r,s) for s in MARKS}==read(RESULT/r/"selection.json")["sha256"]
        old={}
        if r not in RUNS:
            old={(g["step"],g["seed"]):g["actions_sha256"] for g in read(PREVIOUS/r/"games.json")
                 if g["dataset"] in ("validation","formal")}
        by=defaultdict(list)
        actual=Counter()
        for g,h in zip(games(r),stream(RESULT/r/"games.jsonl.gz"),strict=True):
            seq=g.pop("moves")
            points=g.pop("points")
            assert g==h and len(seq)==g["steps"] and sha256(seq.encode()).hexdigest()==g["actions_sha256"]
            assert sum(v for _,v in points)==g["score"]==g["reward_sum"]
            assert 1+sum(row[-1] is not None for row in g["entered"])==g["playable"]
            key=(g["step"],g["seed"])
            if key in old:
                assert old.pop(key)==g["actions_sha256"]
                audits+=1
            by[g["dataset"],g["step"]].append(g)
            actual[g["dataset"]]+=1
            moves+=len(seq)
            total+=1
        assert not old
        winner=min(MARKS,key=lambda s:(-sum(g["score"] for g in by["validation",s]),s))
        assert winner==best[r]
        for row in scores:
            if row["group"]!=r[-2:] or row["method"]!=condition(r):
                continue
            data=by[row["dataset"],roles(winner)[row["role"]]]
            assert len(data)==int(row["n"])
            if data:
                for k in ("score","kills","seconds"):
                    assert abs(float(row[k])-mean(g[k] for g in data))<1e-8
                assert int(row["clear1"])==sum(g["kills"]>=36 for g in data)
        details[r]=actual
        del by
        p.tick(j)
    assert total==read(RESULT/"rechecked.json")["total"]
    for row in load("paired"):
        if row["O1"] and row["X"]:
            assert abs(float(row["X"])-float(row["O1"])-float(row["diff"]))<1e-9
    for name in ("reach","playable","transfer_rates","remaining"):
        for row in load(name):
            a,b=int(row["num"]),int(row["den"])
            assert 0<=a<=b and (abs(float(row["rate"])-a/b)<1e-12 if b else not row["rate"])
    return dict(total=total,evaluation_actions=moves,matched_old_validation_formal=audits,
                actual=details,light_models=len(ALL)*len(MARKS),independent_selection=best)


def verify(p):
    from .learner import Learner
    from . import regression
    p.stage(0,7,"復元監査","完全保存と96環境を復元",6,"audit")
    rows=[]
    for r,seed in RUNS.items():
        restored=audit(r,seed,work=WORK,result=RESULT,learner=partial(Learner,experiment=condition(r)))
        done=read(RESULT/r/"done.json")
        assert all(restored[k]==done[k] for k in ("actions_sha256","checkpoint_sha256","confirmed","pending"))
        assert len(list((RESULT/r).glob("*.npz")))==53
        rows.append(restored)
        gc.collect()
        p.tick(len(rows))
    assert sum(x["updates"] for x in rows)==7485000 and sum(x["steps"] for x in rows)==30000000
    branches(p,True)
    report=arithmetic(p)
    files={Path(row["path"]):row["sha256"] for row in read(RESULT/"replays/index.json") if row.get("path")}
    showcase=RESULT/"replays/showcase.json"
    files[showcase]=digest(showcase)
    p.stage(3,7,"代表試合","全代表リプレイの再生検証",len(files),"audit")
    for j,(path,h) in enumerate(files.items(),1):
        assert digest(path)==h
        replay(path)
        p.tick(j)
    regression.main()
    p.last=0
    save(RESULT/"audit.json",dict(report,restored=rows,lanes=sum(x["reconstructed_lanes"] for x in rows),
        new_models=318,replayed=len(files),counterfactual_branches=6,**inventory(p)))
