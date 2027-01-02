"""Separate loss proxies from confirmed ALE events. Every candidate is traceable to a window."""
from collections import Counter
from phase214 import ALL as OLD
from . import ALL,RESULT,digest
from .evaluate import games
from .io import table
from .analysis import rate


def summarize():
    rows=[]
    transitions=[]
    scans=[]
    checks=[]
    counts=Counter()
    for phase,population in (("2.14",OLD),("2.15",ALL)):
        for r in population:
            for g in games(r,"previous" if phase=="2.14" else "transfers"):
                if digest(RESULT/"windows"/(g["key"]+".jsonl.gz"))!=g["sha256"]:
                    raise ValueError(g["key"])
                base=dict(phase=phase,run=r,dataset=g["dataset"],step=g["step"],seed=g["seed"],key=g["key"])
                whole=g["dataset"] in ("follow","previous")
                if whole:
                    counts[phase]+=1
                    rows.append(dict(base,**{k:g[k] for k in ("steps","frames","score","lives","stage","playable",
                                     "kills","cause","reason")},prefix_verified=phase=="2.15"))
                for t in g["transitions"]:
                    transitions.append(dict(base,**t,ground=g["ground"],cause=g["cause"],
                        loss_in_transfer=any(t["A"]<=int(k)<=(t["B"] or g["frames"]) for k in g["losses"]),
                        survival_300=g["frames"]>=t["A"]+300 if g["reason"]=="game_over" or
                                        g["frames"]>=t["A"]+300 else None))
                flags={h["frame"]:h for h in g["detectors"]}
                for f in sorted(set(flags)|{int(k)-128 for k in g["losses"]}):
                    h=flags.get(f,{})
                    delay=int(bool(g["losses"].get(str(f+128)))) if f+128<=g["frames"] else None
                    old=bool(h.get("old") and h["near"])
                    new=bool(h.get("rise") and h["near"])
                    def status(yes):
                        if delay is None:
                            return "unknown"
                        if delay:
                            return "matched" if yes else "miss_proxy"
                        return "false_proxy" if yes else "negative"
                    tag=h.get("tag","unknown")
                    if g["ground"] and f+128==g["frames"] and tag=="unknown":
                        tag="ground"
                    scans.append(dict(base,**dict(h,frame=f,tag=tag),loss_f=f+128 if delay else None,
                        legacy=status(old),new=status(new),changed=new!=old,window=any(
                        t["A"]-300<=f<=max(t["A"]+300,t["C"] or t["A"]) for t in g["transitions"])))
    assert counts["2.14"]==208
    for phase in counts:
        for stage in (1,2,3):
            part=[t for t in transitions if t["phase"]==phase and t["stage"]==stage and t["dataset"] in ("previous","follow")]
            for k in ("B","C","D","hit","loss_in_transfer","survival_300","no_control_with_hit","no_control_without_hit"):
                subset=part
                if k.startswith("no_control"):
                    subset=[t for t in part if bool(t["hit"])==(k=="no_control_with_hit")]
                    num=sum(not g["C"] for g in subset)
                else:
                    if k=="survival_300":
                        subset=[t for t in part if t[k] is not None]
                    num=sum(bool(g[k]) for g in subset)
                checks.append(dict(phase=phase,stage=stage,event=k,**rate(num,len(subset))))
    table("follow",rows)
    table("transition",transitions)
    table("detectors",scans)
    table("transfer_rates",checks)
    return transitions
