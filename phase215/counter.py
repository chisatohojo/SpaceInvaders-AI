"""Isolated comparison on the pre-existing Phase 2.14 record, outside any evaluation set."""
import numpy as np
from phase20.common import read,save
from phase214.evaluate import preserve
from . import RESULT,WORK,PREVIOUS,model,digest
from .evaluate import write_block,stream
from .transition import examine,NAMES,CODES2
from .io import table

RUN="O4-X-S2"
SEED=54300533
FILE=model(RUN,4800000)
RECORD=PREVIOUS/"replays/clear2.json"
REFERENCE=(3.5534291,3.0782720,3.4290745,3.5704696,3.5466723,3.5190701)


def filename(i):
    return RESULT/"counterfactual"/("original.json" if i is None else f"action{i}_{NAMES[i].lower()}.json")


def check_reference(t,d):
    source=read(RECORD)
    for k in ("actions","scores","lives","kills","stages","seed","sha256","frames","reason"):
        assert t[k]==source[k],k
    assert (d["steps"],d["frames"],d["kills"],d["score"])==(2034,8133,72,1460)
    keys={x[0]:x[1:] for x in d["events"]}
    assert keys[3996]==[36,830,2] and d["transitions"][0]["B"]==4093
    assert keys[7076][0]==66 and keys[7134][0]==68
    assert d["losses"]["7399"]==1 and d["losses"]["8133"]==1
    assert any(x["frame"]==7271 and x["tag"]=="hit" for x in d["detectors"])
    for j,(f,points) in enumerate([(7914,1375),(7944,1405),(7968,1430),(7994,1460)]):
        assert keys[f]==[69+j,points,1]
    h=d["detectors"][-1]
    assert [h[k] for k in ("frame","x","x1","y1","start","stop","delayed")]==[8005,39,46,89,8,12,1]
    assert d["transitions"][1]["B"]==8133 and not d["transitions"][1]["C"]
    b=d["split"]
    assert [b[k] for k in ("frame","remaining","lives","score","kills","greedy")]==[7996,0,1,1460,72,3]
    assert np.allclose(b["q"],REFERENCE,rtol=0,atol=1e-6)


def validate(t):
    if not t.get("intervention"):
        return
    i=t["forced"]
    if not (t["seed"]==SEED and t["intervention_step"]==2000 and t["original"]==3 and
            t["model"]==RUN and t["sha256"]==digest(FILE) and t["actions"][1999]==i and
            i in range(6) and t["notice"]=="参考実験・1手介入あり"):
        raise ValueError("Invalid intervention metadata")


def branches(p,review=False,home=None):
    root=home or RESULT
    summaries=[]
    original=None
    for j,i in enumerate((None,*range(6))):
        if p and j==0:
            p.stage(1 if review else 35,7 if review else 38,RUN,
                "反実仮想分析・全分岐照合" if review else "反実仮想分析・元試合と6分岐",7,
                "audit" if review else "analysis")
        t,d,rows=examine(FILE,RUN,SEED,forced=i,reference=True)
        b=d["split"]
        if i is None:
            check_reference(t,d)
            original=b
        else:
            assert original==b
            t.update(intervention_step=2000,forced=i,original=3,notice="参考実験・1手介入あり",changed=i!=3)
            validate(t)
        third=d["transitions"][1]
        success=i in (0,1,2,4)
        assert (d["score"],d["kills"],d["frames"],d["playable"])==(
            (1570,80,8713,3) if success else (1460,72,8133,2))
        if success:
            assert [third[k] for k in ("B","entry_lives","decision","decisions","D")]==[8091,1,2024,156,8284]
            assert d["events"][-1][0]==8518
        dest=root/"counterfactual"/filename(i).name
        t.update(comparison=d,codes=list(t["codes"]))
        preserve(dest,t,review)
        file=root/"counterfactual"/(dest.stem+".jsonl.gz")
        if review:
            assert list(stream(file))==rows
        elif not file.exists():
            write_block(file,rows)
        at=next(r for r in rows if r["f"]==8005)
        summaries.append(dict(branch=dest.stem,intervention=i is not None,greedy=3,requested=i if i is not None else 3,
            ale=CODES2[i if i is not None else 3],q_gap=b["gap"],x8005=at["player"],near8005=at["near"],
            bit8005=at["rise"],score=d["score"],kills=d["kills"],frames=d["frames"],steps=d["steps"],
            playable=d["playable"],stage3_actions=third["decisions"],candidate=d["cause"],matched=True,
            **{name:b["q"][k] for k,name in enumerate(NAMES)}))
        if p:
            p.tick(j+1)
    if home is None and not review:
        table("counterfactual",summaries)
    return summaries


if __name__=="__main__":
    from .progress import Progress
    p=Progress()
    branches(p,home=WORK/"practice")
    p.write(force=True,state="完了",task="介入・単フレーム事前試験完了")
