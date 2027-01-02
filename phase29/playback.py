"""Replay indexing and inference, independent of windowing and video encoding."""
from collections import defaultdict
from pathlib import Path
import secrets
import numpy as np
from agent import game
from phase1.env import Invaders
from phase1.settings import Config
from phase20.common import read
from phase20.evaluate import weights,qvalues
from phase25.history import initial,advance
from . import digest


def infer(net,x):
    from phase20.evaluate import inputs
    x=inputs(net,x)
    def layer(i,h):
        w,b=net[i]
        return w@h+b
    h=layer(0,x).clip(min=0)
    z=layer(1,h).clip(min=0)
    y=layer(2,z)
    if len(net)==3:
        return dict(x=x,h=h,z=z,q=y)
    a=layer(3,h).clip(min=0)
    raw=layer(4,a)
    return dict(x=x,h=h,z=z,v=y,a=a,raw=raw,q=y+raw-raw.mean())


def links(net):
    if len(net)==3:
        return [(a,b,w) for a,b,(w,_) in zip("xhz","hzq",net)]
    return [(a,b,w) for a,b,(w,_) in zip(("x","h","z","h","a"),("h","z","v","a","raw"),net)]+[
        ("v","q",np.ones((6,1))),("raw","q",np.eye(6)-1/6)]


def learning(path):
    points=defaultdict(list)
    for g in read(path/"games.json",[]):
        if g["kind"]=="V":
            points[g["step"]].append(g["score"])
    return sorted((s,sum(scores)/len(scores)) for s,scores in points.items())


class Playback:
    def __init__(self,path,seed=None,*,comparison=False):
        self.path=Path(path)
        saved=self.path.suffix.lower()==".json"
        d=read(self.path) if saved else {}
        from phase1.episodes import check_penalty
        check_penalty(d)
        self.intervention=bool(d.get("intervention"))
        if self.intervention:
            from phase215.counter import validate
            validate(d)
            if not comparison:
                raise ValueError("参考実験・1手介入あり   watch_counterfactual_phase215.bat 専用")
        self.seed=d["seed"] if saved else seed if seed is not None else 60000000+secrets.randbelow(10000000)
        self.config=Config(**d.get("config",{}))
        self.model=Path(d["weights"]) if d.get("weights") else None if saved else self.path
        self.name=d.get("model",self.path.parent.name)
        from phase210 import ALPHA
        code=self.name[3:5] if self.name[3:5] in ALPHA else "P0" if self.name.startswith(("M1-","T1-","M0-")) else ""
        self.method="均等抽出" if code=="P0" else f"PER   α={ALPHA[code]}" if code else ""
        self.since=0
        if self.name[3:5] in ("E1","E2"):
            self.method=f"層化抽出   目標 {10*int(self.name[4])}%   実測 ―"
        if self.name[3:5] in ("E3","E4"):
            self.method=f"適応型 {2 if self.name[4]=='3' else 4}倍   在庫 ―   実測 ―"
        if self.name[3:5]=="E0":
            self.method="均等抽出"
        self.landmarks=None
        self.net=None
        self.curve=[]
        self.step=self.training_seed=None
        self.layers=[]
        self.actions=[]
        self.ram=[]
        if self.model:
            if saved and (digest(self.model)!=d["sha256"] or d["skip"]!=4):
                raise ValueError("Model hash or frame skip mismatch")
            self.net=weights(self.model)
            if self.net[0][0].shape[1] not in (512,656):
                raise ValueError("Expected 4 x 128 inputs")
            with np.load(self.model) as params:
                if "late_target" in params:
                    rate=f"{float(params['observed']):.2%}" if int(self.model.stem)>10000 else "―"
                    self.method=f"層化抽出   目標 {float(params['late_target']):.0%}   実測 {rate}"
                if "multiplier" in params:
                    self.method=f"適応型 {int(params['multiplier'])}倍   在庫 {float(params['stock']):.2%}   実測 {rate}"
            self.step=int(self.model.stem)
            home=self.model.parent
            if self.name[3:5] not in ("E1","E2","E3","E4"):
                # Legacy PER archived actual draws per 100k. Uniform recorded no counts.
                blocks=[b for b in read(home/"per.json",[]) if b["step"]<=self.step]
                draws=sum(b["draws"] for b in blocks)
                rate=f"{sum(b['sampled'][2] for b in blocks)/draws:.2%}" if draws else "―"
                self.method+=f"   終盤目標 ―   実測 {rate}"
            self.training_seed=read(home/"config.json",{}).get("seed")
            self.curve=learning(home)
            self.links=links(self.net)
        if self.model and not saved:
            from phase20.evaluate import penalty_of,reward_of
            self.config=Config(reward=reward_of(self.model),life_penalty=penalty_of(self.model))
        self.penalty_view=d.get("phase")=="2.13" or self.config.reward=="R2"
        if self.penalty_view:
            self.method=f"均等抽出   /   {self.name}   −{self.config.life_penalty:g}点/機"
        self.observation=getattr(self.net,"method","O1")
        self.formation_view=d.get("phase")=="2.14" or self.observation!="O1"
        if self.formation_view and self.net:
            from phase214 import spec
            if saved and d["input_spec"]!=spec(self.observation):
                raise ValueError("Formation metadata mismatch")
            self.method=self.observation+"   /   均等抽出   /   P  配置・曲線     U  入力群"
        if d.get("phase")=="2.15" or (self.model and self.model.parent.parent.name=="phase215"):
            from phase215.viewer import describe
            describe(self,d)
        self.duel=self.net and len(self.net)==5
        env=Invaders(self.config)
        try:
            obs,_=env.reset(seed=self.seed)
            self.codes=env.codes
            if saved and (list(self.codes)!=d["codes"] or d["fps"]!=60):
                raise ValueError("Replay format")
            state=initial(obs,4)
            while not env.done:
                i=len(self.actions)
                self.ram.append(env.ram.copy())
                if self.net:
                    values=infer(self.net,state)
                    act=int(values["q"].argmax())
                    if self.intervention and i+1==d["intervention_step"]:
                        if act!=d["original"]:
                            raise ValueError("Wrong counterfactual policy")
                        act=d["forced"]
                    if saved and act!=d["actions"][i]:
                        raise ValueError(f"Requested action differs at decision {i}")
                    self.layers.append(values)
                else:
                    act=d["actions"][i]
                self.actions.append(act)
                obs,*_=env.step(act)
                if saved and (env.score,env.lives,env.kills,env.stage)!=tuple(d[k][i] for k in ("scores","lives","kills","stages")):
                    raise ValueError(f"ALE replay mismatch at decision {i}")
                state=advance(state,obs)
            self.frames=env.frames
            self.expected=env.score
            if saved and (env.frames!=d["frames"] or self.actions!=d["actions"] or env.reason!=d["reason"]):
                raise ValueError("End of replay mismatch")
        finally:
            env.close()
        if self.net:
            self.order={}
            self.scales={}
            for k in self.layers[0]:
                data=np.stack([v[k] for v in self.layers])
                self.scales[k]=np.maximum(np.percentile(abs(data),95,axis=0),1e-6)
                power=sum((w*w).sum(axis=0) for src,dst,w in self.links if src==k)
                self.order[k]=np.argsort(-data.std(axis=0)*np.sqrt(power),kind="stable")
        self.reset()
        self.seek(1)

    def reset(self):
        self.ale=game(self.seed,self.config.sticky,skip=1)
        self.since=self.frame=self.score=self.kills=self.clears=0
        self.stage=1
        self.previous=self.image=self.ale.getScreenRGB().copy()
        self.left=int(self.ale.getRAM()[17])
        self.x=int(self.ale.getRAM()[28])
        self.out_frames=0
        self.penalty=0
        self.before_lives=self.ale.lives()

    def jumps(self):
        if self.landmarks is not None:
            return self.landmarks
        from collections import deque
        e=game(self.seed,self.config.sticky,skip=1)
        history=deque([e.getRAM().tolist()],maxlen=130)
        lives=e.lives()
        marks={}
        self.changes=[]
        clear=False
        stage=1
        for f in range(1,self.frames+1):
            e.act(self.codes[self.actions[(f-1)//4]])
            r=e.getRAM().tolist()
            if r[17]==history[-1][17] and r[18:24]!=history[-1][18:24]:
                self.changes.append(f)
                marks["rebase"]=f
            if not clear and r[17] in (6,3,1):
                marks.setdefault(str(r[17]),f)
            if clear and history[-1][17]==0 and r[17]>0:
                marks.setdefault("stage",f)
                stage+=1
            if stage==2 and r[17] in (6,3,1):
                marks.setdefault("s2_"+str(r[17]),f)
            if history[-1][17]>r[17]:
                marks["last"]=f
            clear|=history[-1][17]>0 and r[17]==0
            if e.lives()<lives:
                marks.setdefault("loss",f)
                marks["last_loss"]=f
            if e.lives()<lives and len(history)>=129:
                h=history[-128]
                if (h[42]==4 and history[-129][42]!=4 and
                    any(86<=h[y]<=94 and -1<=h[x]-h[28]<=11 for x,y in [(83,81),(84,82)])):
                    marks.setdefault("hit",f-128)
                    marks["last_hit"]=f-128
            history.append(r)
            lives=e.lives()
        if e.game_over():
            marks["over"]=max(1,self.frames-60)
        self.landmarks=marks
        return marks

    def seek(self,target):
        target=min(self.frames,max(1,int(target)))
        if target<self.frame:
            self.reset()
        while self.frame<target:
            index=self.frame//4
            if self.frame%4==0 and not np.array_equal(self.ram[index],self.ale.getRAM()):
                raise ValueError("Frame sync mismatch")
            self.score+=int(self.ale.act(self.codes[self.actions[index]]))
            self.frame+=1
            if self.frame>=target-1:
                img=self.ale.getScreenRGB().copy()
                self.image=np.maximum(self.previous,img)
                self.previous=img
            if self.frame%4==0 or self.ale.game_over():
                if self.config.reward=="R2":
                    self.penalty+=self.config.life_penalty*max(0,self.before_lives-self.ale.lives())
                self.before_lives=self.ale.lives()
            ram=self.ale.getRAM()
            left=int(ram[17])
            # End the visual warning immediately when the player moves or respawns.
            x=int(ram[28])
            a=self.actions[index]
            outward=(x==35 and a in (2,4)) or (x==117 and a in (3,5))
            self.out_frames=self.out_frames+1 if outward and self.x==x==self.ram[index][28] else 0
            self.x=x
            self.clears+=int(self.left>0 and left==0)
            self.stage+=int(self.left==0 and left>0)
            if left!=self.left:
                self.since=self.frame
            self.left=left
            self.kills=36*self.clears+(36-left if left else 0)
        self.index=(self.frame-1)//4
        self.action=self.actions[self.index]
        self.values=self.layers[self.index] if self.net else None
        if self.frame==self.frames and self.score!=self.expected:
            raise ValueError("Final score mismatch")
