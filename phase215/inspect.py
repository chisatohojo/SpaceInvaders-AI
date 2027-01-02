"""Resumable post-processing with one bounded archive per model and evaluation type."""
from pathlib import Path
import gzip
from phase20.common import read,save,atomic
from phase214 import ALL as OLD_RUNS,model as previous_model,WORK as PREV_WORK
from . import RESULT,PREVIOUS,WORK,ALL,LIMIT,model,digest
from .evaluate import games,Pool,execute,stream,write_block
from .transition import examine
from .detail import detail


def transfer(g):
    run,seed,s=g["run"],g["seed"],g["step"]
    old=g["dataset"]=="previous"
    path=(previous_model if old else model)(run,s)
    _,d,rows=examine(path,run,seed,moves=g["moves"],kind=g["kind"])
    for k in ("steps","score","stage","kills","lives","reason","playable","frames"):
        if k in g and d[k]!=g[k]:
            raise ValueError((k,run,s,seed))
    key=f"{run}_{s}_{g['dataset']}_{seed}"
    # Only compact ±300 frame windows persist. Scores and Q are never fed back.
    target=RESULT/"windows"/(key+".jsonl.gz")
    if not target.exists():
        write_block(target,rows)
    elif list(stream(target))!=rows:
        raise ValueError(target)
    return dict(run=run,step=s,dataset=g["dataset"],seed=seed,key=key,sha256=digest(target),**d)


def old_follow(run):
    prior=read(PREVIOUS/run/"games.json")
    moves=read(PREV_WORK/run/"moves.json")
    return [dict(g,moves=m,dataset="previous") for g,m in zip(prior,moves,strict=True) if g["dataset"]=="follow"]


def diagnostics(p):
    best=read(RESULT/"best.json")
    total=len(ALL)*2+len(OLD_RUNS)+5
    count=0
    with Pool(4) as pool:
        for i,r in enumerate(ALL):
            batch=[g for g in games(r,"plus","follow","IL") if g["step"] in (LIMIT,best[r])]
            p.stage(i,total,r,"単フレーム解析・命中・残敵・割引収益",len(batch),"analysis")
            execute(p,pool,r,"detail",batch,fn=detail)
            del batch
        for i,r in enumerate(ALL):
            batch=[g for g in games(r) if g["clears"] and g["dataset"]!="plus"]
            p.stage(len(ALL)+i,total,r,"単フレーム解析・面移行と被弾候補",len(batch),"analysis")
            execute(p,pool,r,"transfers",batch,fn=transfer)
        for i,r in enumerate(OLD_RUNS):
            batch=old_follow(r)
            p.stage(2*len(ALL)+i,total,r,"旧208試合・移行判定の再解析",len(batch),"analysis")
            count+=execute(p,pool,r,"previous",batch,fn=transfer)
    assert count==208,count
    return total
