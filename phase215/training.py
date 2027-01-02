from pathlib import Path
import gc
import time
from tempfile import TemporaryDirectory

from phase20.common import read,save,atomic
from phase27.progress import stats
from . import CONFIG,WORK,RESULT,RUNS,LIMIT,condition,digest,model,MILESTONES,PILOT
from .progress import Progress,TOTAL


def learn(run,seed,p,index,work=WORK,result=RESULT,end=LIMIT,resume=False):
    from phase20.train import train
    from .learner import Study
    study=Study(condition(run),pilot=result!=RESULT and end>=40000)
    result=train(run,seed,16,p,offset=index*LIMIT,resume=resume,stop=end,root=result,work=work,
                 reward="R0",loss_id="L0",gamma=.99,temporal=(4,3),lr_id="LR1",extension=study)
    if study.pilot:
        result["timer_s"]=study.agent.timer
    return result


def match(run,root,steps):
    from phase20.evaluate import weights,reward_of,penalty_of
    import numpy as np
    for step in steps:
        path=root/run/f"{step:07d}.npz"
        old=model(run,step)
        assert reward_of(path)=="R0" and not penalty_of(path)
        for x,y in zip(weights(path),weights(old),strict=True):
            for a,b in zip(x,y,strict=True):
                assert np.array_equal(a,b)


def benchmark():
    from phase20.train import load_checkpoint
    from .learner import Learner
    p=Progress()
    pilots={}
    jobs=[("O1-S1",50000),("O4-X-S1",50000),("O1-S0",40000),("O4-X-S0",40000)]
    for index,(run,n) in enumerate(jobs):
        seed=PILOT if run.endswith("S0") else 11000000
        p.data.update(run=run,seed=seed,task="再現試験" if seed!=PILOT else "予備測定",
                      trial=n,trial_index=index,trial_count=len(jobs),trial_later=[s for _,s in jobs[index+1:]])
        with TemporaryDirectory(dir=WORK) as tmp:
            root=Path(tmp)
            first=len(p.samples)
            r=learn(run,seed,p,0,root,root,n)
            a=Learner(seed,16,experiment=condition(run))
            meta=load_checkpoint(a,root/(run+".pt"))
            if seed!=PILOT:
                match(run,root,[0,10000,50000])
                source="phase28/M1-S1" if run=="O1-S1" else "phase214/O4-X-S1"
                assert a.actions==(Path("outputs")/source/"train.actions").read_bytes()[:n]
                r.update(actions_match=n,matched_weights=[0,10000,50000])
            speed=(n-10000)/(meta["elapsed"]-meta["history"][0]["run_elapsed"])
            timer=r.pop("timer_s")
            timer["policy_net_and_selection"]=timer["policy"]-timer["features_policy"]
            timer["update_excluding_data"]=timer["update"]-timer["extract"]-timer["features_batch"]
            r.update(after_warmup=speed,updates_s=speed/4,projected_3runs_s=3*LIMIT/speed,
                     seconds=timer,resources=stats(p.samples[first:]),first=a.first,
                     disk_bytes=sum(x.stat().st_size for x in root.rglob("*") if x.is_file()))
            pilots[run]=r
            print(r,flush=True)
            del a,meta
            gc.collect()
    t=sum(v["projected_3runs_s"] for r,v in pilots.items() if r.endswith("S0"))
    save(RESULT/"pilot.json",dict(trials=pilots,train_s=t,total_s=t+16500))
    p.write(force=True,state="完了",task="試走完了")


def compare_initial(a,b):
    import numpy as np
    for key in ("zero","0","10000"):
        for k in a[key]:
            if k!="q" and a[key][k]!=b[key][k]:
                raise ValueError((key,k))
    assert b["update1"]["change"]>0 and b["update1"]["grad"]>0
    errors=[float(np.max(abs(np.array(a[i]["q"])-b[i]["q"]))) for i in ("0","10000")]
    if max(errors)>1e-6:
        raise ValueError(errors)
    return dict(max_abs_q=errors,greedy=True,common=True,rng=True,actions_10000=True,
                extra_grad=b["update1"]["grad"],extra_change=b["update1"]["change"])


def training(p,resuming):
    from phase20.train import load_checkpoint
    from phase28.learner import parameters
    from .learner import Learner
    assert parameters()["M1"]==82631
    for index,(run,seed) in enumerate(RUNS.items()):
        d=RESULT/run
        path=WORK/(run+".pt")
        done=read(d/"done.json")
        if done:
            if not resuming or digest(path)!=done["checkpoint_sha256"]:
                raise RuntimeError("Final checkpoint mismatch")
            p.data["states"][run]="完了"
            continue
        start=time.time()
        p.data["states"][run]="実行中"
        p.write(force=True,run=run,seed=seed,task="再開準備中" if path.exists() else "ランダム初期化",
                unit_total=0,run_elapsed=0,speed=None,total=index*LIMIT,remaining=None,eta=None,step=0)
        if p.pause:
            raise InterruptedError("Resource reserve")
        first=len(p.samples)-1
        p.data["task"]="正式学習　均等抽出・16並列"
        r=learn(run,seed,p,index,resume=resuming and path.exists())

        a=Learner(seed,16,experiment=condition(run))
        meta=load_checkpoint(a,path)
        assert a.steps==LIMIT and a.updates==1247500 and len(a.actions)==LIMIT
        assert meta["games"]==read(d/"episodes.json")
        atomic(WORK/run/"train.actions",lambda f:f.write(a.actions))
        for name,rows in (("updates",a.samples),("history",meta["history"]),("td",meta["td"])):
            save(d/(name+".json"),rows)
        save(d/"initial.json",a.initial)
        assert a.initial["10000"]["actions"]==__import__("hashlib").sha256(a.actions[:10000]).hexdigest()
        assert max(meta["seeds"])<seed+100000
        r.update(first=a.first,input_spec=a.input_spec,seeds=meta["seeds"],max_seed=max(meta["seeds"]))
        del a,meta,rows
        gc.collect()
        r.update(architecture="M1",resources=stats(p.samples[first:]),wall_s=time.time()-start,
                 checkpoint_sha256=digest(path),actions_sha256=digest(WORK/run/"train.actions"))
        save(d/"done.json",r)
        print(r,flush=True)
        p.data["states"][run]="完了"
    save(RESULT/"milestone.json",[read(WORK/f"milestone_{i}.json") for i in MILESTONES])
    save(RESULT/"fairness.json",{f"S{i}":compare_initial(*[read(RESULT/f"{m}-S{i}/initial.json")
         for m in ("O1","O4-X")]) for i in (4,5,6)})
