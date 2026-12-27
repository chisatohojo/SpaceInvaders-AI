from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime
from statistics import mean
import os
from time import perf_counter, time

from .common import ROOT, RESULT, STATUS, RUNS, SETTINGS, STEPS, Progress, disk_check, read, save, usage


@contextmanager
def exclusive():
    ROOT.mkdir(exist_ok=True, parents=True)
    with (STATUS.parent/"job.lock").open("a+b") as f:
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def run_all(command, n, device):
    from .evaluate import evaluate
    review = command=="evaluate"
    config = dict(SETTINGS, parallel=n, device=device)
    manifest = RESULT/"config.json"
    output = ROOT/datetime.now().strftime("review-%Y%m%d-%H%M%S") if review else RESULT
    if not review:
        if command=="train" and manifest.exists():
            raise FileExistsError("Experiment exists. Use resume_phase20.bat.")
        if command=="resume" and read(manifest)!=config:
            raise ValueError("Missing or mismatched experiment configuration")
        disk_check()
        save(manifest,config)
    else:
        output.mkdir(parents=True)
        print(output,flush=True)
    previous=read(STATUS,{}) if command=="resume" else {}
    p=Progress(elapsed=previous.get("elapsed",0))
    states=p.data["states"]
    for run in RUNS:
        if (output/run/"done.json").exists():
            states[run]="完了"
    try:
        for i,(run,seed) in enumerate(RUNS.items()):
            if states[run]=="完了":
                continue
            earlier=[read(output/k/"done.json") for k in RUNS if states[k]=="完了"]
            # Until the first evaluation finishes, ETA includes training time only.
            p.eval_seconds=mean(item["eval_s"] for item in earlier) if earlier else 0.
            p.samples.clear()
            states[run]="評価中" if review else "学習中"
            p.write(force=True,run=run,seed=seed,step=0,total=i*STEPS,task="初期化中",
                    unit_total=None,unit_done=0,remaining=None,eta=None,run_elapsed=0,
                    **dict.fromkeys(("epsilon","updates","high","stage","mean_score","survival",
                                     "loss","q","kills","clear","speed")))
            print(datetime.now(),run,"start",flush=True)
            t0=perf_counter()
            trained=read(RESULT/run/"trained.json")
            if not trained:
                if review:
                    raise FileNotFoundError(f"Not trained: {run}")
                from .train import train
                p.write(force=True,task=f"学習中   {device.upper()}   {n} 並列 ・ 4手ごとに更新")
                trained=train(run,seed,n,p,i*STEPS,resume=command=="resume",device=device)
            train_wall=perf_counter()-t0
            train_usage=usage(p.samples)
            states[run]="評価中"
            last=read(RESULT/run/"history.json")[-1]
            p.write(force=True,**dict(last,task="検証の準備中",unit_total=520,unit_done=0,
                    run_elapsed=train_wall,eta=(5-i)*(p.eval_seconds+(0 if review else STEPS/trained["steps_s"])),
                    total=(i+1)*STEPS))
            report=evaluate(run,p,out=output/run)
            elapsed=perf_counter()-t0
            record=dict(**trained,**report,wall_s=elapsed,train_wall_s=train_wall,resources=train_usage,
                        started=time()-elapsed,
                        full_resources=usage(p.samples),finished=time())
            save(output/run/"done.json",record)
            print(datetime.now(),record,flush=True)
            states[run]="完了"
            p.write(force=True,task=f"{run} 完了",remaining=0,run_elapsed=elapsed)
        p.write(force=True,state="完了",task="全6ランの評価完了",total=6*STEPS,step=STEPS,eta=0,remaining=0)
    except BaseException as error:
        status="中断" if isinstance(error,(KeyboardInterrupt,InterruptedError)) else "異常終了"
        if p.data["run"] in states:
            states[p.data["run"]]=status
        p.write(force=True,state=status,task=f"{status}  {str(error)[:50]}")
        raise


def main():
    parser=ArgumentParser()
    parser.add_argument("command",choices=["train","resume","evaluate","bench"])
    parser.add_argument("--envs",type=int,choices=[4,16],default=16)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    with exclusive():
        if args.command=="bench":
            from .bench import main as benchmark
            benchmark(args.device)
        else:
            run_all(args.command,args.envs,args.device)


if __name__=="__main__":
    main()
