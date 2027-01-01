"""Independent scalar decoder and actual 60 Hz raster check before defining O4."""
from collections import Counter
from pathlib import Path
import numpy as np
from agent import game
from phase20.common import read,save
from . import RESULT
from .progress import Progress

FIXED=[Path(f"research/phase{p}/replays/{n}.json") for p,n in [
    (213,"follow_deepest"),(213,"new_follow_kills"),(213,"matched_R0"),
    (213,"matched_R2-25"),(213,"matched_R2-50"),(212,"independent_kills"),(210,"matched_P1")]]


def decode(r):
    return [[int(r[26])+16*j for j in range(6) if int(b)&(1<<j)] for b in r[18:24]]


def frame_check(path,pixels=True):
    d=read(path)
    e=game(d["seed"],d["config"]["sticky"],skip=1)
    r=e.getRAM().tolist()
    coords=decode(r)
    events=[]
    boundaries=[]
    marked={}
    errs=Counter()
    ranges={k:set() for k in ("base","player","left","drop","x")}
    f=score=clears=kills=0
    stage=1
    offsets={k:Counter() for k in ("player","formation","previous","y","kill","after_kill")}
    lastkill=-1
    for i,a in enumerate(d["actions"],1):
        b=r
        bc=coords
        ev=[]
        for _ in range(4):
            prev=r
            before=coords
            score+=int(e.act(d["codes"][a]))
            f+=1
            r=e.getRAM().tolist()
            coords=decode(r)
            stage+=int(prev[17]==0 and r[17]>0)
            clears+=int(prev[17]>0 and not r[17])
            kills=36*clears+(36-r[17] if r[17] else 0)
            if r[17]<prev[17]:
                lastkill=f
            if r[17]==prev[17] and r[18:24]!=prev[18:24]:
                event=dict(frame=f,decision=i,stage=stage,left=r[17],old=prev[18:24],new=r[18:24],
                           base=[prev[26],r[26]],same=before==coords,x_before=before,x_after=coords)
                events.append(event)
                ev.append(f)
            if f in (3924,4021,6280,6297,6316,6317,6425) and path==FIXED[0]:
                marked[str(f)]=dict(left=r[17],mask=r[18:24],base=r[26],rows=coords,stage=stage,kills=kills,
                                   marker=r[42],player=r[28],bullet=[r[83],r[81],r[84],r[82]])
            if sum(map(len,coords))!=r[17]:
                errs["count"]+=1
            for k,j in zip(("base","player","left","drop"),(26,28,17,16)):
                ranges[k].add(r[j])
            for xs in coords:
                ranges["x"].update(xs)
            if pixels:
                red=e.getScreenRGB()[:,:,0]
                y,x=np.nonzero(red[:195]==134)
                if len(x) and r[17] and prev[17]:
                    for key,arr in (("formation",coords),("previous",before)):
                        off=int(x.min())-min(min(v) for v in arr if v)
                        offsets[key][off]+=1
                        if key=="formation" and f-lastkill in (0,1):
                            offsets["kill" if f==lastkill else "after_kill"][off]+=1
                    offsets["y"][int(y.min())-2*r[16]-18*(5-max(j for j,v in enumerate(coords) if v))]+=1
                _,px=np.nonzero(red[185:195]==50)
                if len(px):
                    offsets["player"][int(px.min())-r[28]]+=1
            if e.game_over():
                break
        if ev:
            boundaries.append(dict(events=ev,step=i,same=bc==coords,changed=b[18:24]!=r[18:24],delta=b[17]-r[17]))
        assert [score,e.lives(),kills,stage]==[d[k][i-1] for k in ("scores","lives","kills","stages")]
    assert f==d["frames"]
    return dict(path=str(path),seed=d["seed"],frames=f,decisions=i,score=score,kills=kills,stage=stage,
                changes=len(events),preserved=sum(x["same"] for x in events),
                decision_preserved=sum(b["changed"] and b["same"] for b in boundaries),
                ranges={k:[min(v),max(v)] for k,v in ranges.items()},errors=dict(errs),
                offsets={k:dict(v) for k,v in offsets.items()},events=events,boundaries=boundaries,marked=marked)


def main():
    p=Progress()
    files=FIXED+sorted(Path("research/phase213/replays").glob("R*-S?_*.json"))[::3]
    p.stage(0,1,"RAM検査","旧リプレイを1フレームずつ実測",len(files))
    rows=[]
    for i,path in enumerate(files):
        rows.append(frame_check(path,i<7))
        p.tick(i+1)
    total={k:sum(r[k] for r in rows[:7]) for k in ("frames","decisions","kills","changes","preserved","decision_preserved")}
    save(RESULT/"probe.json",dict(fixed=total,rows=rows))
    print(total,len(rows),min(r["ranges"]["x"][0] for r in rows),max(r["ranges"]["x"][1] for r in rows),
          sum(r["errors"].get("count",0) for r in rows))
    print(rows[0]["marked"])
    for key in rows[0]["offsets"]:
        c=sum((Counter(r["offsets"][key]) for r in rows[:7]),Counter())
        print(key,sum(c.values()),c.most_common(6))
    p.write(force=True,state="完了",task="敵配置RAMの実測完了")


if __name__=="__main__":
    main()
