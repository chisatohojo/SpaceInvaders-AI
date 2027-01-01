"""Greedy RAM-only inference. Keep ALE instrumentation outside the policy."""
from functools import lru_cache
from multiprocessing import get_context
from statistics import mean, median, pstdev
from time import perf_counter

import numpy as np

from phase1.env import Invaders
from phase1.episodes import Trace, replay
from phase1.settings import SEEDS, Config, PROTOCOLS
from .common import ROOT, RESULT, STEPS, MARKS, read, save, DEFAULT_GAMMA

VAL = range(20_000_000,20_000_020)


@lru_cache(maxsize=8)
def loss_of(path):
    from .common import LOSSES
    with np.load(path,allow_pickle=False) as f:
        if "loss_id" not in f:
            return None
        lid=str(f["loss_id"])
        if str(f["loss_name"])!=LOSSES[lid]["loss"] or str(f["beta"])!=str(LOSSES[lid]["beta"]):
            raise ValueError("Loss metadata mismatch")
        return lid


@lru_cache(maxsize=12)
def gamma_of(path):
    with np.load(path,allow_pickle=False) as f:
        gamma=float(f.get("gamma",DEFAULT_GAMMA))
    if not 0 < gamma < 1:
        raise ValueError("Invalid gamma")
    return gamma


def discounted(rewards,gamma):
    g=0.
    for r in reversed(rewards):
        g=r+gamma*g
        yield g


def moments(q,mc):
    q,mc=np.asarray(q,dtype=float),np.asarray(mc,dtype=float)
    diff=q-mc
    return dict(n=len(q),q=float(q.sum()),mc=float(mc.sum()),qq=float(q@q),
                mm=float(mc@mc),qm=float(q@mc),abs_error=float(abs(diff).sum()),
                squared_error=float(diff@diff))


@lru_cache(maxsize=8)
def reward_of(path):
    with np.load(path,allow_pickle=False) as f:
        value=str(f.get("reward","R0"))
        if value=="R2" or "life_penalty" in f or "condition" in f:
            if "life_penalty" not in f or "condition" not in f or "reward" not in f:
                raise ValueError("Missing penalty metadata")
            pair=(value,float(f["life_penalty"]))
            if {"R0":("R0",0),"R2-25":("R2",25),"R2-50":("R2",50)}.get(str(f["condition"]))!=pair:
                raise ValueError("Penalty label mismatch")
    if value not in ("R0","R1","R2","R3"):
        raise ValueError("Unknown model reward")
    return value


@lru_cache(maxsize=8)
def penalty_of(path):
    if reward_of(path)!="R2":
        return 0
    with np.load(path,allow_pickle=False) as f:
        return int(f["life_penalty"])


class FormationWeights(list):
    def __init__(self,net,f,path):
        from pathlib import Path
        from phase214 import spec,condition
        super().__init__(net)
        self.method=str(f.get("observation",""))
        path=Path(path)
        meta=read(path.parent/"config.json",{})
        if self.method not in ("O4-X","O4-B") or self.method!=condition(path.parent.name):
            raise ValueError("Missing or mixed formation method")
        expected=dict(spec(self.method),train_seed=meta.get("seed"))
        if (meta.get("input_spec")!=expected or meta.get("run")!=path.parent.name
                or path.stem!=f'{int(f["step"]):07d}'
                or any(k not in f or f[k].item()!=v for k,v in expected.items())):
            raise ValueError("Formation metadata mismatch")


@lru_cache(maxsize=3)
def weights(path):
    with np.load(path, allow_pickle=False) as f:
        arch=str(f.get("architecture","M0"))
        if arch not in ("M0","M1"):
            raise ValueError("Unknown model type")
        names=("shared","value.0","value.2","advantage.0","advantage.2") if arch=="M1" else (0,2,4)
        net = [(f[f"{i}.weight"], f[f"{i}.bias"]) for i in names]
        width=net[0][0].shape[1]
        if width==656:
            net=FormationWeights(net,f,path)
            if arch!="M1":
                raise ValueError("Expected M1")
        if arch=="M1" and [w.shape for w,b in net]!=[(128,656 if width==656 else 512),(64,128),(1,64),(64,128),(6,64)]:
            raise ValueError("Dueling shape mismatch")
        observation = observation_of(net)
        if str(f.get("observation","O1")) != getattr(net,"method",observation):
            raise ValueError("Input width disagrees with observation metadata")
        if int(f.get("history_length",1))!=(4 if net[0][0].shape[1] in (512,656) else 1):
            raise ValueError("Stack width mismatch")
        return net


def observation_of(net):
    return {128:"O1",264:"O2",512:"O1",656:"O1"}[net[0][0].shape[1]]


@lru_cache(maxsize=16)
def temporal_of(path):
    with np.load(path,allow_pickle=False) as f:
        return int(f.get("history_length",1)),int(f.get("n_step",1))


def check_schedule(path,code,step):
    import json
    from phase26 import SCHEDULES,rate
    with np.load(path,allow_pickle=False) as f:
        if (str(f["lr_id"])!=code or int(f["step"])!=step or
            json.loads(str(f["schedule"]))!=SCHEDULES[code] or float(f["lr"])!=rate(SCHEDULES[code],step)):
            raise ValueError("Model learning rate mismatch")


def inputs(net,obs,ablate=False):
    if hasattr(net,"method"):
        from phase214.features import encode
        return encode(obs,net.method,ablate)
    if ablate:
        raise ValueError("No extra features")
    return obs


def qvalues(net, obs, ablate=False):
    obs=inputs(net,obs,ablate)
    if len(net)==5:
        def linear(i,x):
            w,b=net[i]
            return w @ x+b
        common=np.maximum(linear(0,obs),0)
        value=linear(2,np.maximum(linear(1,common),0))
        adv=linear(4,np.maximum(linear(3,common),0))
        return value+adv-adv.mean(axis=-1,keepdims=True)
    for w,b in net[:-1]:
        obs = np.maximum(w @ obs + b, 0)
    w,b = net[-1]
    return w @ obs + b


def episode(job,observer=None,*,ablate=False):
    path, step, kind, seed, *expected = job
    net = weights(path)
    scheme=reward_of(path)
    lid=loss_of(path)
    gamma=gamma_of(path)
    qs,returns=[],[]
    if expected and expected!=[scheme]:
        raise ValueError("Wrong reward for evaluation")
    env = Invaders(Config(observation=observation_of(net),reward=scheme,life_penalty=penalty_of(path), **PROTOCOLS.get(kind, PROTOCOLS["L"])))
    obs,_ = env.reset(seed=seed)
    length,horizon=temporal_of(path)
    if length>1:
        from phase25.history import initial,advance
        obs=initial(obs,length)
    actions, rewards = [], []
    value = left = right = 0
    events=kill_points=other_points=raw_sum=0
    try:
        while not env.done:
            q = qvalues(net, obs,ablate)
            action = int(np.argmax(q))
            value += float(q[action])
            if lid:
                qs.append(float(q[action]))
            actions.append(action)
            left += int(env.ram[28] == 35)
            right += int(env.ram[28] == 117)
            before=env.kills
            current, reward, _, _, info = env.step(action)
            obs=advance(obs,current) if length>1 else current
            if observer is not None:
                observer(env,action,reward,info)
            delta=info["raw_reward"]
            raw_sum+=delta
            if delta>0:
                events+=1
                if env.kills>before:
                    kill_points+=delta
                else:
                    other_points+=delta
            rewards.append(reward)
        g = total = 0
        for g in discounted(rewards,gamma):
            total += g
            if lid:
                returns.append(g)
        assert raw_sum==env.score
        extra=dict(reward=scheme,reward_sum=sum(rewards),events=events,
                   kill_points=kill_points,other_points=other_points) if lid or expected or scheme!="R0" else {}
        if lid:
            extra.update(loss_id=lid,values=moments(qs,returns[::-1]))
        return dict(step=step, kind=kind, seed=seed, score=env.score, kills=env.kills,**extra,
                    seconds=env.frames/60, stage=env.stage, clears=env.clears,
                    perfect_first=int(bool(env.clears) and not env.milestones[0]["losses"]),
                    lives=env.lives, reason=env.reason, steps=env.steps, left=left, right=right,
                    counts=np.bincount(actions, minlength=6).tolist(), q=value/env.steps,
                    mc=total/env.steps, moves="".join(map(str,actions)))
    finally:
        env.close()


def summary(rows):
    scores = [x["score"] for x in rows]
    steps = sum(r["steps"] for r in rows)
    frac = [int(x)/steps for x in np.sum([r["counts"] for r in rows],axis=0)]
    return dict(step=rows[0]["step"], kind=rows[0]["kind"], n=len(rows),
                mean_score=mean(scores), std_game=pstdev(scores), median=median(scores),
                max_score=max(scores), min_score=min(scores),
                kills=mean(r["kills"] for r in rows), seconds=mean(r["seconds"] for r in rows),
                stage=mean(r["stage"] for r in rows),
                **{f"clear{i}":mean(r["clears"]>=i for r in rows) for i in (1,2,3)},
                perfect_first=mean(r["perfect_first"] for r in rows),
                **{f"a{i}":x for i,x in enumerate(frac)}, fire=frac[1]+frac[4]+frac[5],
                left_move=frac[2]+frac[4],right_move=frac[3]+frac[5],
                **{k+"_edge":sum(r[k] for r in rows)/steps for k in ("left","right")},
                **{k:sum(r[k]*r["steps"] for r in rows)/steps for k in ("q","mc")})


def save_trace(path, row, name, model=None, observation=None):
    if observation is None:
        observation=observation_of(weights(model)) if model else "O1"
    reward=row.get("reward",reward_of(model) if model else "R0")
    if model and reward_of(model)!=reward:
        raise ValueError("Wrong reward for replay")
    kwargs={}
    if reward=="R2" or "life_penalty" in row:
        coefficient=row.get("life_penalty",penalty_of(model) if model else None)
        if (reward,coefficient) not in (("R0",0),("R2",25),("R2",50)) or (model and penalty_of(model)!=coefficient):
            raise ValueError("Wrong penalty for replay")
        kwargs["life_penalty"]=coefficient
    env = Invaders(Config(observation=observation,reward=reward, **kwargs, **PROTOCOLS.get(row.get("kind"), PROTOCOLS["L"])))
    try:
        env.reset(seed=row["seed"])
        trace = Trace(env, name, str(model).replace(chr(92),"/") if model else None)
        if "formation" in row:
            from phase214 import spec
            method=row["formation"]
            if model and getattr(weights(model),"method","O1")!=method:
                raise ValueError("Replay input mismatch")
            trace.data.update(phase="2.14",input_spec=spec(method),architecture="M1",exploration=not bool(model))
        if kwargs:
            trace.data.update(phase="2.13",reward=reward,life_penalty=coefficient,
                              condition="R0" if not coefficient else f"R2-{coefficient}")
        if name.startswith(("M0-","M1-")):
            trace.data["architecture"]=name[:2]
            if model and (len(weights(model))==5)!=(name[:2]=="M1"):
                raise ValueError("Replay architecture mismatch")
        for a in row.get("moves",row.get("actions")):
            env.step(int(a))
            trace.add(env,int(a))
        if not env.done or (env.score,env.kills,env.frames/60)!=(row["score"],row["kills"],row["seconds"]):
            raise ValueError(f"trace mismatch {name}")
        temp = path.with_suffix(".tmp")
        if temp.exists():
            temp = path.with_suffix(f".{perf_counter():.6f}.tmp")
        trace.save(env,temp)
        replay(temp)
        temp.replace(path)
    finally:
        env.close()


def evaluate(run, progress, root=RESULT, out=None, workers=6, work=ROOT, observation="O1", review=False,
             reward="R0",loss_id=None,gamma=None,temporal=None,lr_id=None):
    folder = root/run
    out = out or folder
    history = {r["step"]:r for r in read(folder/"history.json")}
    models = {s:folder/f"{s:07d}.npz" for s in MARKS}
    games, curve, formal = [], [], []
    started = perf_counter()
    done = 0
    expected = len(MARKS)*len(VAL)+260
    if review and (folder/"done.json").exists():
        expected=read(folder/"done.json")["evaluated"]
    base = progress.data.get("run_elapsed",0)
    full_left = progress.data.get("eta",0) or 0
    with get_context("spawn").Pool(workers) as pool:
        def play(step,kind,seeds):
            nonlocal done
            if lr_id:
                check_schedule(models[step],lr_id,step)
            if temporal_of(models[step])!=(temporal or (1,1)):
                raise ValueError("Temporal settings mismatch")
            if gamma_of(models[step])!=(DEFAULT_GAMMA if gamma is None else gamma):
                raise ValueError("Model gamma mismatch")
            if loss_of(models[step])!=loss_id:
                raise ValueError("Model loss mismatch")
            if reward_of(models[step])!=reward:
                raise ValueError("Model reward mismatch")
            if observation_of(weights(models[step]))!=observation:
                raise ValueError("Wrong observation space for experiment")
            rows = []
            task = {"V":"検証", "S":"正式評価 S", "L":"正式評価 L"}[kind]
            if review:
                task="再評価 / "+task
            jobs = [(models[step],step,kind,seed) for seed in seeds]
            for row in pool.imap(episode,jobs):
                if gamma is not None:
                    row.update(gamma=gamma)
                if temporal:
                    row.update(history_length=temporal[0],n_step=temporal[1])
                rows.append(row)
                done += 1
                elapsed = perf_counter()-started
                remaining = elapsed*(expected-done)/done
                progress.write(task=f"{task}   {step:,} 手のモデル",unit_done=done,unit_total=expected,
                               remaining=remaining,eta=full_left+remaining,run_elapsed=base+elapsed)
            games.extend(rows)
            return summary(rows)

        for step in MARKS:
            row = play(step,"V",VAL)
            h = history.get(step,{})
            row.update(loss=h.get("loss"), train_q=h.get("q"), train_s=h.get("run_elapsed",0))
            curve.append(row)
        # Tie-break by earlier training step. Freeze selection before the first formal game.
        best = max(curve,key=lambda x:x["mean_score"])["step"]
        save(out/"curve.json",curve)
        save(out/"selection.json",dict(best=best, criterion="validation mean, earliest tie"))
        expected=len(MARKS)*len(VAL)+(130 if best==STEPS else 260)
        for step in dict.fromkeys([STEPS,best]):
            for kind in ("S","L"):
                formal.append(play(step,kind,SEEDS[kind]))
    for row in games:
        if row["kind"]=="V" and row["seed"]==VAL.start and row["step"] in (0,10000,100000,500000,STEPS):
            save_trace(out/"replays"/f'{row["step"]:07d}.json',row,run,models[row["step"]])
    save(out/"games.json",[{k:v for k,v in g.items() if k!="moves"} for g in games])
    moves_root = work/run if out == folder else out
    save(moves_root/"moves.json",[g["moves"] for g in games])
    save(out/"formal.json",formal)
    return dict(best=best, evaluated=len(games), eval_s=perf_counter()-started)
