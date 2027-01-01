from pathlib import Path
import argparse
import gc
import time
from tempfile import TemporaryDirectory

from phase20.__main__ import exclusive
from phase20.common import read,save,atomic
from phase27.progress import stats
from . import CONFIG,WORK,RESULT,RUNS,LIMIT,condition,cost,reward,digest,model
from .progress import Progress,TOTAL


def learn(run,seed,p,index,work=WORK,result=RESULT,end=LIMIT,resume=False):
    from phase20.train import train
    from .learner import Study
    study=Study(condition(run))
    return train(run,seed,16,p,offset=index*LIMIT,resume=resume,stop=end,root=result,work=work,
                 reward=reward(run),loss_id="L0",gamma=.99,temporal=(4,3),lr_id="LR1",extension=study)


def match(run,root,steps):
    from phase20.evaluate import weights,reward_of,penalty_of
    import numpy as np
    for step in steps:
        path=root/run/f"{step:07d}.npz"
        old=model("R0-"+run[-2:],step)
        assert reward_of(path)==reward(run) and penalty_of(path)==cost(run)
        for x,y in zip(weights(path),weights(old),strict=True):
            for a,b in zip(x,y,strict=True):
                assert np.array_equal(a,b)


def benchmark():
    from phase20.train import load_checkpoint
    from .learner import Learner
    p=Progress()
    pilots={}
    for index,(run,n) in enumerate([("R0-S1",50000),("R2-25-S1",40000),("R2-50-S1",40000)]):
        seed=CONFIG["pilot_seed"] if cost(run) else 11000000
        p.data.update(run=run,seed=seed,task="再現試験" if not cost(run) else "予備測定",trial=n,trial_index=index)
        with TemporaryDirectory(dir=WORK) as tmp:
            root=Path(tmp)
            r=learn(run,seed,p,0,root,root,n)
            a=Learner(seed,16,experiment=condition(run))
            meta=load_checkpoint(a,root/(run+".pt"))
            if not cost(run):
                match(run,root,[0,10000,50000])
                assert a.actions==Path("outputs/phase28/M1-S1/train.actions").read_bytes()[:n]
                r.update(actions_match=n,matched_weights=[0,10000,50000])
            else:
                speed=(n-10000)/(meta["elapsed"]-meta["history"][0]["run_elapsed"])
                r.update(after_warmup=speed,projected_3runs_s=3*LIMIT/speed,
                         life_penalty=cost(run),total_lost=a.total_lost)
            pilots[run]=r
            print(r,flush=True)
            del a,meta
            gc.collect()
    save(RESULT/"pilot.json",pilots)
    p.write(force=True,state="完了",task="試走完了")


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
        p.data["states"][run]="学習中"
        p.write(force=True,run=run,seed=seed,task="再開準備中" if path.exists() else "ランダム初期化",
                unit_total=0,run_elapsed=0,remaining=None,eta=None,step=0,life_penalty=cost(run))
        if p.pause:
            raise InterruptedError("Resource reserve")
        first=len(p.samples)-1
        p.data["task"]="正式学習　均等抽出・16並列"
        r=learn(run,seed,p,index,resume=resuming and path.exists())
        match(run,RESULT,[0,10000])
        a=Learner(seed,16,experiment=condition(run))
        meta=load_checkpoint(a,path)
        assert a.steps==LIMIT and a.updates==1247500 and len(a.actions)==LIMIT
        assert meta["games"]==read(d/"episodes.json")
        assert a.total_lost==sum(g["losses"] for g in meta["games"])+sum(a.lost)
        atomic(WORK/run/"train.actions",lambda f:f.write(a.actions))
        for name,rows in (("updates",a.samples),("history",meta["history"]),("td",meta["td"])):
            save(d/(name+".json"),rows)
        r.update(total_lost=a.total_lost,penalty=a.total_lost*cost(run))
        del a,meta,rows
        gc.collect()
        r.update(architecture="M1",resources=stats(p.samples[first:]),wall_s=time.time()-start,
                 checkpoint_sha256=digest(path),actions_sha256=digest(WORK/run/"train.actions"))
        save(d/"done.json",r)
        print(r,flush=True)
        p.data["states"][run]="完了"
    save(RESULT/"milestone.json",read(WORK/"milestone.json"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("train","resume","evaluate","bench","audit"))
    cmd=parser.parse_args().command
    with exclusive(WORK):
        if read(RESULT/"config.json")!=CONFIG:
            raise ValueError("Run preflight first, check frozen config")
        if cmd=="bench":
            if (WORK/"started.json").exists():
                raise FileExistsError("Formal study already started")
            return benchmark()
        if cmd=="train":
            if any(WORK.glob("*.pt")) or any((RESULT/r).exists() for r in RUNS) or (WORK/"started.json").exists():
                raise FileExistsError("Use resume_phase213.bat")
            if not read(RESULT/"tests.json") or not read(RESULT/"pilot.json") or read(RESULT/"seeds.json")["matches"]:
                raise ValueError("Missing tests, trials or seed conflict")
            save(WORK/"started.json",CONFIG)
        elif cmd=="resume" and read(WORK/"started.json")!=CONFIG:
            raise ValueError("No matching experiment")
        p=Progress(cmd=="resume",formal=True)
        if cmd=="train":
            from phase25.gui import launch
            launch()
        try:
            if cmd in ("resume","train"):
                training(p,cmd=="resume")
            p.high_water=TOTAL
            p.data.update(total=TOTAL,states=dict.fromkeys(RUNS,"完了"))
            if cmd!="audit":
                from .evaluate import evaluate
                evaluate(p,cmd=="evaluate")
            from .audit import verify
            verify(p)
            if cmd in ("resume","train"):
                save(RESULT/"resources.json",dict(stats(p.samples),elapsed=p.data["elapsed"]))
            p.write(force=True,state="完了",task="復元・再評価・集計・旧資産照合完了",eta=0,remaining=0)
        except BaseException as error:
            state="中断" if isinstance(error,(KeyboardInterrupt,InterruptedError,MemoryError)) else "異常終了"
            p.write(force=True,state=state,task=f"{state} {str(error)[:48]}")
            save(WORK/f"stop_{int(time.time())}.json",p.data)
            raise


if __name__=="__main__":
    main()
