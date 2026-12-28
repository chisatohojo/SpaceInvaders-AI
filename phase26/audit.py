from hashlib import sha256
import numpy as np
from phase20.common import MARKS,STEPS,read,save
from phase20.evaluate import check_schedule
from . import ALL,RUNS,RESULT,folder,label,rate,SCHEDULES


def equal_weights(a,b):
    with np.load(a) as x,np.load(b) as y:
        return all(np.array_equal(x[k],y[k]) for k in x.files if k.endswith((".weight",".bias")))


def select(run):
    d=folder(run)
    points=read(d/"curve.json")
    best=lambda subset:max(subset,key=lambda x:x["mean_score"])["step"]
    normal=best(points)
    nonzero=best(points[1:])
    assert normal==read(d/"selection.json")["best"]
    if normal!=nonzero:
        assert normal==0 and nonzero==10000 and equal_weights(d/"0000000.npz",d/"0010000.npz")
    return dict(Final=STEPS,Best=normal,BestNonzero=nonzero,after_updates=best(points[2:]))


def compare_prefix(run):
    ref=run.replace("LR2","LR0")
    a,b=folder(run),folder(ref)
    marks=[m for m in MARKS if m<=500000]
    assert all(equal_weights(a/f"{m:07d}.npz",b/f"{m:07d}.npz") for m in marks)
    skip={"eta","remaining","run_elapsed","speed","total","lr","lr_id"}
    def history(d):
        return [{k:v for k,v in row.items() if k not in skip} for row in read(d/"history.json")[:50]]
    assert history(a)==history(b)
    assert read(a/"td.json")[:49]==read(b/"td.json")[:49]
    def games(d):
        return [g for g in read(d/"episodes.json") if g["step"]<=500000]
    assert games(a)==games(b)
    def validation(name):
        rows=read(folder(name)/"games.json")
        moves=read(folder(name,True)/"moves.json")
        return [(g,m) for g,m in zip(rows,moves,strict=True) if g["step"] in marks and g["kind"]=="V"]
    va=validation(run)
    assert va==validation(ref)
    data=(folder(run,True)/"train.actions").read_bytes()[:500000]
    assert len(data)==500000
    # Old runs retained only representative training trajectories and all validation actions.
    checked={}
    for g in read(b/"records.json").values():
        if g["step"]<=500000:
            lane=(g["seed"]-ALL[ref])%16
            end=g["step"]
            seq=data[end-16*len(g["actions"])+lane:end:16]
            assert seq==bytes(g["actions"])
            checked[str(g["seed"])]=len(seq)
    return dict(run=run,reference=ref,marks=marks,history_points=50,td_windows=49,episodes=len(games(a)),
                validation_games=len(va),validation_actions=sum(len(m) for g,m in va),
                retained_training_actions=checked,full_training_reference=False,
                prefix_sha256=sha256(data).hexdigest(),excluded_history_fields=sorted(skip))


def audit_training():
    for run in RUNS:
        d=folder(run)
        code=label(run)
        for mark in MARKS:
            check_schedule(d/f"{mark:07d}.npz",code,mark)
            if mark<=10000:
                assert equal_weights(d/f"{mark:07d}.npz",folder(run.replace(code,"LR0"))/f"{mark:07d}.npz")
        h=read(d/"history.json")
        for r in h:
            assert r["step"]==r["pending"]+r["confirmed"] and r["updates"]==(r["step"]-10000)//4
            assert r["lr"]==rate(SCHEDULES[code],r["step"])
        samples=read(d/"updates.json")
        assert [x["update"] for x in samples]==list(range(250,247501,250))
        assert all(x["lr"]==rate(SCHEDULES[code],x["step"]) for x in samples)
        assert len((folder(run,True)/"train.actions").read_bytes())==STEPS
    save(RESULT/"prefix_audit.json",[compare_prefix(r) for r in RUNS if label(r)=="LR2"])
