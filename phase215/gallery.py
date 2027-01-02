"""Deterministic, auditable replay selection. Exploratory actions have no reconstructed weights."""
from collections import defaultdict
from phase1.env import Invaders
from phase1.settings import Config,PROTOCOLS
from phase1.episodes import Trace,replay
from phase20.common import read,save,atomic
from phase214.evaluate import preserve
from . import RESULT,WORK,ALL,RUNS,LIMIT,model,condition,spec,folder,digest
from .evaluate import games,roles
from .io import table

LABELS=("train_score","train_kills","validation","formal","independent","kills","survival",
        "first","perfect","second","third_control","first73","first80","third_clear",
        "chain","lives","last_one","transfer_hit","transfer_ok","deep","matched_best","matched_final")


def training_game(run,g):
    root=WORK/run if run in RUNS else folder(run)
    if run not in RUNS:
        from pathlib import Path
        root=Path("outputs")/root.parent.name/root.name
    moves=(root/"train.actions").read_bytes()
    n=(round(g["seconds"]*60)+3)//4
    start=g["step"]-16*n+(g["seed"]-ALL[run])%16
    assert start>=0
    return dict(g,run=run,dataset="training",kind="L",moves=moves[start:start+16*n:16])


def record(g,role):
    run=g["run"]
    train=g["dataset"]=="training"
    e=Invaders(Config(**PROTOCOLS.get(g["kind"],PROTOCOLS["L"])))
    e.reset(seed=g["seed"])
    t=Trace(e,run,None if train else model(run,g["step"]).as_posix())
    try:
        for a in g["moves"]:
            e.step(int(a))
            t.add(e,int(a))
        assert (e.done,e.score,e.kills,e.frames)==(True,g["score"],g["kills"],round(60*g["seconds"]))
        return dict(t.data,phase="2.15",architecture="M1",intervention=False,input_spec=spec(condition(run)),
             training_seed=ALL[run],step=g["step"],dataset=g["dataset"],role=role,exploration=train,
             frames=e.frames,milestones=e.milestones,reason=e.reason)
    finally:
        e.close()


def select(run,best,transfers):
    chosen={}
    for label,k in (("train_score","score"),("train_kills","kills")):
        chosen[label]=training_game(run,max(read(folder(run)/"episodes.json"),key=lambda g:g[k]))
    lookup={(t["step"],t["seed"]):t for t in transfers if t["run"]==run and t["dataset"]=="follow" and t["stage"]==1}
    def take(name,by=None):
        if name not in chosen or by and by(g)>by(chosen[name]):
            chosen[name]=g
    for g in games(run):
        ds=g["dataset"]
        category="validation" if ds=="validation" else "formal" if ds in ("S","L") else "independent"
        take(category,lambda u:u["score"])
        if category=="independent":
            take("kills",lambda u:u["kills"])
        take("survival",lambda u:u["seconds"])
        if g["clears"]:
            take("first")
            take("chain",lambda u:u["clears"])
            take("lives",lambda u:max(x[1] for x in u["cleared_at"]))
        for name,flag in (("perfect",g["perfect_first"]),("second",g["clears"]>=2),("third_control",g["playable"]>=3),
            ("first73",g["kills"]>=73),("first80",g["kills"]>=80),("third_clear",g["clears"]>=3)):
            if flag:
                take(name)
        if g["kills"]==35:
            take("last_one")
        if ds=="follow":
            take("deep",lambda u:u["kills"])
            t=lookup[g["step"],g["seed"]]
            if t["hit"]:
                take("transfer_hit")
            if t["C"] and not t["hit"]:
                take("transfer_ok")
        if ds=="IL" and g["seed"]==55200000:
            if g["step"]==best:
                take("matched_best")
            if g["step"]==LIMIT:
                take("matched_final")
    return chosen


def gallery(p,transfers):
    best=read(RESULT/"best.json")
    dest=RESULT/"replays"
    manifest=[]
    def put(run,label,g):
        if g is None:
            manifest.append(dict(run=run,label=label,status="未達"))
            return
        role=("Best" if g["step"]==best[run] else "Final" if g["step"]==LIMIT else "checkpoint")
        if g["dataset"]=="training":
            role="exploration"
        if label in ("matched_best","matched_final"):
            role=label.split("_")[1].title()
        tag=g["dataset"]
        path=dest/run/f"{tag}_{g['step']}_{g['seed']}.json"
        if not path.exists():
            save(path,record(g,role))
        trace=read(path)
        assert trace["actions"]==list(map(int,g["moves"])) and trace["scores"][-1]==g["score"]
        manifest.append(dict(run=run,label=label,status="保存",role=role,dataset=tag,seed=g["seed"],step=g["step"],
                        score=g["score"],kills=g["kills"],seconds=g["seconds"],path=path.as_posix(),
                        sha256=digest(path),exploration=trace["exploration"]))
    for j,run in enumerate(ALL):
        selected=select(run,best[run],transfers)
        for label in LABELS:
            put(run,label,selected.get(label))
        p.tick(j+1)
    for i in range(1,7):
        runs=[f"{m}-S{i}" for m in ("O1","O4-X")]
        pairs=[{g["seed"]:g for g in games(r,"IL") if g["step"]==best[r]} for r in runs]
        for label,sign in (("advantage_X",1),("advantage_O1",-1)):
            t=max(pairs[0],key=lambda k:sign*(pairs[1][k]["score"]-pairs[0][k]["score"]))
            for r,probes in zip(runs,pairs):
                put(r,label,probes[t])
    p.tick(13)
    case=max((r for r in manifest if r.get("label") in ("independent","formal")),key=lambda g:g["kills"])
    from pathlib import Path
    preserve(dest/"showcase.json",read(Path(case["path"])),False)
    table("replays",manifest)
    save(dest/"index.json",manifest)
