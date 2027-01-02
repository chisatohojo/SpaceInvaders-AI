"""Replay at both skip lengths. Each subframe is a measurement, not a new action."""
from collections import deque
from hashlib import sha256
from struct import pack
import numpy as np
from agent import game
from phase1.env import Invaders,CODES
from phase1.settings import Config,PROTOCOLS
from phase1.episodes import Trace
from phase25.history import initial,advance
from phase29.playback import infer
from phase20.evaluate import weights
from . import spec,condition

NAMES=("NOOP","FIRE","LEFT","RIGHT","LEFTFIRE","RIGHTFIRE")
CODES2=tuple(map(int,CODES["A2"]))
assert [c.name for c in CODES["A2"]]==list(NAMES)


def near(r):
    return any(86<=r[j]<=94 and -1<=r[i]-r[28]<=11 for i,j in ((83,81),(84,82)))


def markers(b,r):
    old=r[42]==4 and b[42]!=4
    rise=bool((r[42]&4) and not (b[42]&4))
    return old,rise,near(r)


def examine(path,run,seed,moves=None,forced=None,reference=False,kind="L"):
    if forced is not None and (not reference or forced not in range(6) or seed!=54300533):
        raise ValueError("Intervention outside the reference experiment")
    net=weights(path)
    env=Invaders(Config(**PROTOCOLS[kind]))
    obs,_=env.reset(seed=seed)
    x=initial(obs,4)
    single=game(seed,.25,skip=1)
    r=single.getRAM().tolist()
    assert bytes(r)==env.ram.tobytes()
    trace=Trace(env,run,path.as_posix())
    trace.data.update(phase="2.15",input_spec=spec(condition(run)),architecture="M1",exploration=False,
                      intervention=forced is not None)
    f=score=clears=kills=0
    lives=single.lives()
    prefix=sha256(bytes(r))
    split={}
    events=[]
    transitions=[]
    rises={}
    losses={}
    snapshots={}
    path_rows=[]
    recent=deque(maxlen=301)
    end=-1
    jumps={}
    def mark(key):
        jumps.setdefault(key,[]).append(f)
    while not env.done:
        step=env.steps+1
        y=infer(net,x)
        q=y["q"].tolist()
        greedy=int(y["q"].argmax())
        act=greedy
        if step==2000 and reference:
            split=dict(frame=f,step=step,score=score,kills=kills,lives=lives,remaining=r[17],player=r[28],
                       ram_sha256=sha256(bytes(r)).hexdigest(),prefix_sha256=prefix.hexdigest(),
                       actions_sha256=sha256(bytes(trace.data["actions"])).hexdigest(),
                       q=q,greedy=greedy,gap=max(q)-sorted(q)[-2])
            if forced is not None:
                act=forced
        if moves is not None and int(moves[step-1])!=act:
            raise ValueError((run,seed,step))
        if transitions and transitions[-1]["B"] and not transitions[-1]["C"]:
            transitions[-1].update(C=f+1,decision=step,obs_frame=f)
            jumps.setdefault("control",[]).append(f+1)
        if transitions and transitions[-1]["C"]:
            transitions[-1]["decisions"]+=1
        obs,*_=env.step(act)
        trace.add(env,act)
        x=advance(x,obs)
        for sub in range(4):
            b=r
            score+=int(single.act(CODES2[act]))
            f+=1
            r=single.getRAM().tolist()
            if reference and f<=7996:
                prefix.update(pack("<iB",score,act)+bytes(r))
            old,rise,nearby=markers(b,r)
            before=lives
            lives=single.lives()
            lost=before-lives
            over=single.game_over()
            clear=b[17]>0 and r[17]==0
            entered=b[17]==0 and r[17]>0
            launch=b[85]==246 and (r[85]==85 or (r[85]==127 and b[43:70]!=r[43:70]))
            if clear:
                clears+=1
                mark("clear")
                transitions.append(dict(stage=clears,A=f,A_boundary=env.frames,score=score,lives=lives,
                    B=None,C=None,D=None,entry_lives=None,decision=None,shot=None,decisions=0,obs_frame=None))
            if entered:
                mark("spawn")
                transitions[-1].update(B=f,B_boundary=env.frames,entry_lives=lives)
            n=36*clears+(36-r[17] if r[17] else 0)
            if n!=kills:
                events.append([f,n,score,lives])
                if n in (72,73,80):
                    mark("k"+str(n))
                if b[17]==36 and clears:
                    transitions[-1]["D"]=f
                kills=n
            if launch and transitions and transitions[-1]["B"] and not transitions[-1]["shot"]:
                transitions[-1]["shot"]=f
            if old or rise or lost or entered or clear or over or f-16 in rises:
                red=single.getScreenRGB()[:,:,0]
                snapshots[f]=int((red[185:195]==50).sum())
            if old or rise:
                rises[f]=dict(frame=f,old=old,rise=rise,start=b[42],stop=r[42],near=nearby,
                    transition=bool(not r[17] and clears),x=r[28],x1=r[83],y1=r[81],x2=r[84],y2=r[82],
                    pixels=snapshots[f],kills=kills)
            if lost:
                losses[f]=lost
            d=dict(f=f,step=step if not sub else None,score=score,lives=lives,kills=kills,left=r[17],
                   bits=bytes(r[18:24]).hex(),player=r[28],shot_x=r[87],shot_y=r[85],x1=r[83],y1=r[81],
                   x2=r[84],y2=r[82],base=r[26],height=r[16],r42=r[42],old=old,rise=rise,near=nearby,
                   lost=lost,A=clear,B=entered,C=bool(transitions and f==transitions[-1]["C"]),
                   over=over,ship_color_pixels=snapshots.get(f))
            if not sub:
                d.update(action=act,q=q,v=float(y["v"][0]),gap=max(q)-sorted(q)[-2],obs_frame=f-1)
            recent.append(d)
            if clear:
                path_rows.extend(row for row in recent if row["f"]>end)
                end=f+300
            elif f<=end or (transitions and not transitions[-1]["C"]):
                path_rows.append(d)
                end=max(end,f)
            if reference and f>=7000 and (not path_rows or path_rows[-1]["f"]!=f):
                path_rows.append(d)
            if over:
                break
        if (env.frames,env.score,env.kills,env.lives,env.ram.tobytes())!=(f,score,kills,lives,bytes(r)):
            raise ValueError(("skip mismatch",seed,step))
    if moves is not None:
        assert len(moves)==env.steps
    floors=np.where(single.getScreenRGB()[:195,:,0]==134)[0]
    depth=max((r[16]+9*i for i,m in enumerate(r[23:17:-1]) if m),default=-1)
    ground=bool(depth>=76 and floors.size and floors.max()>=185 and over)
    for t in rises.values():
        g=t["frame"]
        delay=losses.get(g+128,0) if g+128<=f else None
        t.update(delayed=delay,pixels16=snapshots.get(g+16),
                 tag=("transition_hit" if t["transition"] else "hit") if t["near"] and delay and t["rise"]
                     else "unknown")
        if t["tag"]=="transition_hit":
            jumps.setdefault("transfer_hit",[]).append(g)
    last=rises.get(f-128,{})
    cause="censored" if not over else last.get("tag","unknown")
    if ground and cause=="unknown":
        cause="ground"
    for i,t in enumerate(transitions):
        stop=transitions[i+1]["A"] if i+1<len(transitions) else f
        t.update(survival_s=(stop-t["B"]+1)/60 if t["B"] else None,
                 control_s=(stop-t["C"]+1)/60 if t["C"] else None,
                 stop=stop,game_over=f if over else None,final_kills=kills,
                 hit=next((v["frame"] for v in rises.values() if t["A"]<=v["frame"]<(t["B"] or f+1)
                           and v["tag"]=="transition_hit"),None))
    # Merge overlapping windows (reference includes the full final approach).
    path_rows=sorted({d["f"]:d for d in path_rows}.values(),key=lambda d:d["f"])
    trace.data.update(jumps=jumps,frames=f,reason=env.reason,milestones=env.milestones)
    report=dict(frames=f,steps=env.steps,score=score,lives=lives,stage=env.stage,kills=kills,
                reason=env.reason,cause=cause,ground=ground,split=split,events=events,transitions=transitions,
                losses={str(k):v for k,v in losses.items()},detectors=list(rises.values()),
                playable=1+sum(bool(t["C"]) for t in transitions),skip_boundaries=env.steps)
    env.close()
    return trace.data,report,path_rows
