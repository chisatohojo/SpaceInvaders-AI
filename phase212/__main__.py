"""Train only E3/E4 and evaluate six conditions."""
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
    study=Study(run[3:5])
    return train(run,seed,16,p,offset=index*LIMIT,resume=resume,stop=end,root=result,work=work,
                 loss_id="L0",gamma=.99,temporal=(4,3),lr_id="LR1",extension=study)


def benchmark():
    from .learner import Study
    from phase20.train import train
    from .telemetry import summarize
    from tempfile import TemporaryDirectory
    trials={}
    for code in ("E3","E4"):
        with TemporaryDirectory(dir=WORK) as tmp:
            from pathlib import Path
            root=Path(tmp)
            p=Progress(work=root)
            study=Study(code)
            r=train("pilot",18009912,16,p,stop=40000,root=root,work=root,loss_id="L0",gamma=.99,
                    temporal=(4,3),lr_id="LR1",extension=study)
            h=read(root/"pilot/history.json")
            speed=30000/(h[-1]["run_elapsed"]-h[0]["run_elapsed"])
            buf=study.agent.buffer
            b=dict(r,resources=stats(p.samples),counters=summarize(root/"resources.csv"),
                   after_warmup=speed,updates_s=speed/4,expected_s=3*LIMIT/speed,multiplier=buf.multiplier,
                   draw_us=buf.draw_ns/7500000,label_us_per_vector=buf.label_ns/2500000)
            trials[code]=b
            print(b,flush=True)
    save(WORK/"pilot.json",trials)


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
        a=Learner(seed,16,replay_id=run[3:5])
        meta=load_checkpoint(a,path)
        assert a.steps==LIMIT and a.updates==1247500 and len(a.actions)==LIMIT
        assert meta["games"]==read(d/"episodes.json")
        atomic(WORK/run/"train.actions",lambda f:f.write(a.actions))
        save(d/"updates.json",a.samples)
        assert len(a.buffer.blocks)==50 and a.buffer.batches==a.updates
        save(d/"strata.json",a.buffer.report())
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
                raise FileExistsError("Use resume_phase212.bat")
            if read(WORK/"seeds.json",{}).get("matches")!=[] or not (WORK/"pilot.json").exists():
                raise RuntimeError("Need unused seeds and benchmark")
            save(path,CONFIG)
            save(RESULT/"pilot.json",read(WORK/"pilot.json"))
            save(RESULT/"sampling_test.json",read(WORK/"sampling_test.json"))
            save(RESULT/"micro.json",read(WORK/"micro.json"))
        elif read(path)!=CONFIG:
            raise ValueError("Configuration mismatch")
        p=Progress(command=="resume",formal=True)
        from phase25.gui import launch
        launch()
        try:
            if command!="evaluate":
                training(p,command=="resume")
            else:
                p.data["states"]=dict.fromkeys(RUNS,"完了")
            from .evaluate import evaluate
            evaluate(p,command=="evaluate")
            p.write(force=True,state="完了",task="再現性検証・事後分析完了",eta=0,remaining=0)
            if command!="evaluate":
                save(RESULT/"resources.json",dict(stats(p.samples),elapsed=p.data["elapsed"]))
        except BaseException as error:
            state="中断" if isinstance(error,(KeyboardInterrupt,InterruptedError,MemoryError)) else "異常終了"
            p.write(force=True,state=state,task=f"{state} {str(error)[:48]}")
            raise


if __name__=="__main__":
    main()
