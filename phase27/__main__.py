"""Train in order, freeze selection, replay the evaluations and regenerate reports."""
import argparse
import time
from phase20.__main__ import exclusive
from phase20.common import read,save,atomic
from . import BASE,EXTRA,LIMIT,RUNS,WORK,RESULT,CONFIG,Extension
from .progress import Progress,stats


def extend(p,index,run,seed):
    from phase20.train import train,load_checkpoint
    from phase26.learner import ScheduledAgent
    import torch
    torch.set_num_threads(1)
    e=Extension()
    d=RESULT/run
    e.prepare(run)
    if (d/"done.json").exists():
        if not (WORK/(run+".pt")).exists():
            raise FileNotFoundError(run+" final checkpoint")
        return
    p.data["states"][run]="学習中"
    p.run_start=time.time()
    p.write(force=True,run=run,seed=seed,task="完全チェックポイント復元中",unit_total=0,
            run_elapsed=0,remaining=None,eta=None)
    if p.pause:
        raise InterruptedError("Resource reserve")
    start=len(p.samples)-1
    result=train(run,seed,16,p,offset=index*LIMIT,resume=True,stop=LIMIT,root=RESULT,
                 work=WORK,loss_id="L0",gamma=.99,temporal=(4,3),lr_id="LR1",extension=e)
    # Verify the final restart file, not only the exported online network.
    a=ScheduledAgent(seed,16,"LR1")
    a.config=CONFIG
    m=load_checkpoint(a,WORK/(run+".pt"))
    e.check_start(a,m)
    if (a.steps,a.updates)!=(LIMIT,(LIMIT-10000)//4):
        raise ValueError("Incomplete final state")
    atomic(WORK/run/"train.actions",lambda f:f.write(a.actions))
    seconds=m["elapsed"]-m["baseline_elapsed"]
    result.update(train_s=seconds,steps_s=EXTRA/seconds,extra=EXTRA,extra_updates=EXTRA//4,
                  elapsed_with_source=m["elapsed"],session_wall_s=time.time()-p.run_start,
                  final_restored=True,resources=stats(p.samples[start:]))
    save(d/"done.json",result)
    print(run,result,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("train","resume","evaluate"))
    command=parser.parse_args().command
    with exclusive(WORK):
        path=RESULT/"config.json"
        if command=="train":
            if path.exists() or any(WORK.glob("*.pt")):
                raise FileExistsError("Use resume_phase27.bat")
            save(path,CONFIG)
        elif read(path)!=CONFIG:
            raise ValueError("Configuration mismatch")
        p=Progress(command=="resume")
        from phase25.gui import launch
        launch()
        try:
            for index,(run,seed) in enumerate(RUNS.items()):
                if command!="evaluate":
                    extend(p,index,run,seed)
                if not (RESULT/run/"done.json").exists():
                    raise ValueError("Training is incomplete")
                p.data["states"][run]="完了"
            from .evaluate import evaluate
            evaluate(p,review=command=="evaluate")
            p.write(force=True,state="完了",task="再現性検証・事後分析完了",eta=0,remaining=0)
            if command!="evaluate":
                save(RESULT/"resources.json",dict(stats(p.samples),elapsed=p.data["elapsed"]))
        except BaseException as error:
            state="中断" if isinstance(error,(KeyboardInterrupt,InterruptedError)) else "異常終了"
            p.write(force=True,state=state,task=f"{state} {str(error)[:55]}")
            raise


if __name__=="__main__":
    main()
