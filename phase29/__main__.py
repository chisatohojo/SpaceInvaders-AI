"""Run exactly three sequential, fresh M1 replicates and evaluate both architectures."""
import argparse
import time
from phase20.__main__ import exclusive
from phase20.common import read,save,atomic
from phase27.progress import stats
from . import CONFIG,LIMIT,WORK,RESULT,RUNS,STATUS,digest
from .progress import Progress


def learn(run,seed,p,index,work=WORK,result=RESULT,end=LIMIT,resume=False):
    from phase20.train import train
    from .learner import Study
    return train(run,seed,16,p,offset=index*LIMIT,resume=resume,stop=end,root=result,work=work,
                 loss_id="L0",gamma=.99,temporal=(4,3),lr_id="LR1",extension=Study())


def benchmark():
    from .learner import parameters
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=WORK) as tmp:
        from pathlib import Path
        root=Path(tmp)
        p=Progress(work=root)
        r=learn("pilot",18009900,p,0,root,root,40000)
        h=read(root/"pilot/history.json")
        speed=30000/(h[-1]["run_elapsed"]-h[0]["run_elapsed"])
        b=dict(r,resources=stats(p.samples),parameters=parameters(),after_warmup=speed,expected_s=3*LIMIT/speed)
        save(WORK/"pilot.json",b)
        print(b,flush=True)


def training(p,resuming):
    from phase20.train import load_checkpoint
    from .learner import Learner,parameters
    assert parameters()=={"M0":82950,"M1":82631}
    for index,(run,seed) in enumerate(RUNS.items()):
        d=RESULT/run
        path=WORK/(run+".pt")
        if (d/"done.json").exists():
            if not resuming or not path.exists() or digest(path)!=read(d/"done.json")["checkpoint_sha256"]:
                raise RuntimeError("Final checkpoint mismatch")
            p.data["states"][run]="完了"
            continue
        start=time.time()
        p.data["states"][run]="学習中"
        p.write(force=True,run=run,seed=seed,task="再開準備中" if path.exists() else "ランダム初期化",
                unit_total=0,run_elapsed=0,remaining=None,eta=None)
        if p.pause:
            raise InterruptedError("Resource reserve")
        first=len(p.samples)-1
        p.data["task"]="正式学習　16並列　LR1固定"
        r=learn(run,seed,p,index,resume=resuming and path.exists())
        a=Learner(seed,16)
        meta=load_checkpoint(a,path)
        assert a.steps==LIMIT and a.updates==1247500 and len(a.actions)==LIMIT
        assert meta["games"]==read(d/"episodes.json")
        atomic(WORK/run/"train.actions",lambda f:f.write(a.actions))
        save(d/"updates.json",a.samples)
        assert len(a.buffer.blocks)==50 and sum(x["draws"] for x in a.buffer.blocks)==32*a.updates
        save(d/"per.json",a.buffer.blocks)
        save(d/"history.json",meta["history"])
        save(d/"td.json",meta["td"])
        del a,meta
        r.update(architecture="M1",resources=stats(p.samples[first:]),wall_s=time.time()-start,
                 checkpoint_sha256=digest(path),actions_sha256=digest(WORK/run/"train.actions"))
        save(d/"done.json",r)
        print(r,flush=True)
        p.data["states"][run]="完了"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("train","resume","evaluate","bench"))
    command=parser.parse_args().command
    with exclusive(WORK):
        if command=="bench":
            return benchmark()
        path=RESULT/"config.json"
        if command=="train":
            if path.exists() or any(WORK.glob("*.pt")):
                raise FileExistsError("Use resume_phase29.bat")
            save(path,CONFIG)
            save(RESULT/"pilot.json",read(WORK/"pilot.json"))
        elif read(path)!=CONFIG:
            raise ValueError("Configuration mismatch")
        p=Progress(command=="resume")
        from phase25.gui import launch
        launch()
        try:
            if command!="evaluate":
                training(p,command=="resume")
            else:
                p.data["states"]=dict.fromkeys(RUNS,"完了")
            from .evaluate import evaluate
            evaluate(p,command=="evaluate")
            if command!="evaluate":
                from .preview import export
                export(p,latest=True)
            p.write(force=True,state="完了",task="再現性検証・事後分析完了",eta=0,remaining=0)
            if command!="evaluate":
                save(RESULT/"resources.json",dict(stats(p.samples),elapsed=p.data["elapsed"]))
        except BaseException as error:
            state="中断" if isinstance(error,(KeyboardInterrupt,InterruptedError,MemoryError)) else "異常終了"
            p.write(force=True,state=state,task=f"{state} {str(error)[:48]}")
            raise


if __name__=="__main__":
    main()
