"""Read-only 70-kill case. RAM after each frame, network output at the preceding decision."""
from collections import Counter
from phase20.common import save
from phase20.analysis import table
from phase29.playback import Playback
from phase24.shots import diagnose
from phase210.endgame import formation
from .endgame import End,examine
from .evaluate import play
from . import RESULT,LIMIT,folder


def audit(root):
    path="research/phase210/replays/matched_P1.json"
    t=Playback(path)
    run=t.name
    g=play((run,"focus",LIMIT,"L",50200007))
    assert (run,t.frames,t.seed,g["score"],g["kills"])==("M1-P1-S2",8384,50200007,1420,70)
    assert list(map(int,g["moves"]))==t.actions
    obs=End()
    diag,shots=diagnose((run,"focus",g,g["moves"],folder(run)),obs)
    segments=examine((run,g,g["moves"]))
    launch={s["frame"]:s for s in shots}
    marks=t.jumps().copy()
    marks.update(over_frame=t.frames,s2_4=next(x["start"] for x in segments if x["stage"]==2 and x["left"]==4))
    for x in obs.losses:
        if x["nearby"] and x["terminal"]:
            marks["final_hit"]=x["frame"]-128
    t.reset()
    rows=[]
    x=int(t.ale.getRAM()[28])
    for f in range(1,t.frames+1):
        t.seek(f)
        r=t.ale.getRAM().tolist()
        v=t.values
        a=v["raw"]
        row=dict(frame=f,stage=t.stage,left=t.left,score=t.score,lives=t.ale.lives(),ram=bytes(r).hex(),
            **formation(r),dx=r[28]-x,decision=t.index,action=t.action,fire=int(t.action in (1,4,5)),
            shot=launch.get(f,{}).get("result"),v=float(v["v"][0]),
            **{f"q{i}":float(q) for i,q in enumerate(v["q"])},
            **{f"a{i}":float(adv) for i,adv in enumerate(a-a.mean())})
        rows.append(row)
        x=r[28]
    assert t.score==1420 and t.kills==70
    start,end=marks["s2_4"],marks["s2_3"]
    part=rows[start:end]
    results=Counter(r["shot"] for r in part if r["shot"])
    window=dict(frames=end-start,shots=dict(results),fire_frames=sum(x["fire"] for x in part),
                dx=dict(Counter(x["dx"] for x in part)),x_range=[min(x["x"] for x in part),max(x["x"] for x in part)],
                commands=dict(Counter(x["action"] for x in part)),edge=sum(x["x"] in (35,117) for x in part))
    result=dict(marks=marks,keyframes={k:rows[f-1] for k,f in marks.items()},losses=obs.losses,
                segments=segments,window=window,diagnosis=diag)
    root.mkdir(exist_ok=True,parents=True)
    save(root/"focus.json",result)
    table("frames70",rows,root)
    table("shots70",[{**dict(delay=None,lag=None),**r} for r in shots],root)
    return result


if __name__=="__main__":
    d=audit(RESULT)
    print(d["marks"],d["window"],d["losses"])
