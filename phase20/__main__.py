from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime
from statistics import mean
import os
from time import perf_counter, time

from .common import ROOT, STATUS, STEPS, Progress, disk_check, read, save, usage, settings_for, locations, REWARD_SETTINGS


@contextmanager
def exclusive(root=ROOT):
    root.mkdir(exist_ok=True, parents=True)
    STATUS.parent.mkdir(exist_ok=True, parents=True)
    with (STATUS.parent/"job.lock").open("a+b") as f:
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def run_all(command, n, device, observation="O1", phase22=False,phase23=False,phase24=False,phase25=False,phase26=False):
    from .common import LOSS_SETTINGS,LOSSES,GAMMA_SETTINGS
    from .evaluate import evaluate
    review = command=="evaluate"
    work, result, status_file = locations(observation,phase22,phase23,phase24)
    config = dict(GAMMA_SETTINGS if phase24 else LOSS_SETTINGS if phase23 else REWARD_SETTINGS if phase22 else settings_for(observation), parallel=n, device=device)
    if phase25:
        from phase25 import WORK as work, RESULT as result, STATUS as status_file, SETTINGS, CONDITIONS, condition
        config=dict(SETTINGS,parallel=n,device=device)
    if phase26:
        from phase26 import WORK as work, RESULT as result, STATUS as status_file, SETTINGS, label
        config=dict(SETTINGS,parallel=n,device=device)
    runs = config["runs"]
    manifest = result/"config.json"
    output = work/datetime.now().strftime("review-%Y%m%d-%H%M%S") if review else result
    if not review:
        if command=="train" and manifest.exists():
            raise FileExistsError("Experiment exists. Use the matching resume command.")
        if command=="resume" and read(manifest)!=config:
            raise ValueError("Missing or mismatched experiment configuration")
        disk_check(work)
        save(manifest,config)
    else:
        output.mkdir(parents=True)
        print(output,flush=True)
    previous=read(status_file,{}) if command=="resume" else {}
    p=Progress(status_file,previous.get("elapsed",0),observation,work)
    p.data["review"]=review
    if (phase25 or phase26) and not review:
        from phase25.gui import launch
        p.write(force=True)
        launch()
    states=p.data["states"]
    for run in runs:
        if (result/run/"nonfinite.json").exists():
            states[run]="非有限値"
        if (output/run/"done.json").exists():
            states[run]="完了"
    try:
        for i,(run,seed) in enumerate(runs.items()):
            if states[run] in ("完了","非有限値"):
                continue
            earlier=[read(output/k/"done.json") for k in runs if states[k]=="完了"]
            reward=config["reward"][run] if phase22 else "R0"
            gamma=config["gamma"][run.split("-")[1]] if phase24 else None
            if phase24:
                p.data.update(gamma=gamma)
            temporal=None
            if phase25:
                temporal=CONDITIONS[condition(run)]
                gamma=config["gamma"]
                p.data.update(history_length=temporal[0],n_step=temporal[1])
            lr_id=label(run) if phase26 else None
            if phase26:
                temporal=(4,3)
                gamma=config["gamma"]
                p.data.update(history_length=4,n_step=3,lr_id=lr_id,lr=config["lr"][lr_id]["initial"])
            lid="L0" if phase24 or phase25 or phase26 else run.split("-")[1] if phase23 else None
            if lid:
                p.data.update(loss_id=lid,loss_name=LOSSES[lid]["loss"],beta=LOSSES[lid]["beta"],
                              mae=None,grad_norm=None,clip_rate=None)
            if phase22:
                p.data.update(reward=reward,mae=None,linear_rate=None,mean_reward=None)
            # Until the first evaluation finishes, ETA includes training time only.
            p.eval_seconds=mean(item["eval_s"] for item in earlier) if earlier else 0.
            if review and not earlier:
                p.eval_seconds=read(result/run/"done.json",{}).get("eval_s",0.)
            p.samples.clear()
            states[run]="評価中" if review else "学習中"
            p.write(force=True,run=run,seed=seed,step=0,total=i*STEPS,task="初期化中",
                    unit_total=None,unit_done=0,remaining=None,eta=None,run_elapsed=0,
                    **dict.fromkeys(("epsilon","updates","high","stage","mean_score","survival",
                                     "loss","q","kills","clear","speed")))
            print(datetime.now(),run,"start",flush=True)
            t0=perf_counter()
            trained=read(result/run/"trained.json")
            if trained and phase26 and trained.get("lr_id")!=lr_id:
                raise ValueError("Trained schedule mismatch")
            if trained and phase25 and (trained["history_length"],trained["n_step"])!=temporal:
                raise ValueError("Trained temporal settings mismatch")
            if trained and phase24 and trained.get("gamma")!=gamma:
                raise ValueError("Trained gamma mismatch")
            if not trained:
                if review:
                    raise FileNotFoundError(f"Not trained: {run}")
                from .train import train
                p.write(force=True,task=f"学習中   {device.upper()}   {n} 並列 ・ 4手ごとに更新")
                try:
                    trained=train(run,seed,n,p,i*STEPS,resume=command=="resume",device=device,
                                  root=result,work=work,observation=observation,reward=reward,loss_id=lid,gamma=gamma,temporal=temporal,lr_id=lr_id)
                except FloatingPointError:
                    if not phase23 or not (result/run/"nonfinite.json").exists():
                        raise
                    states[run]="非有限値"
                    p.write(force=True,task="非有限値を記録、次のランへ")
                    continue
            train_wall=perf_counter()-t0
            train_usage=usage(p.samples)
            states[run]="評価中"
            last=read(result/run/"history.json")[-1]
            p.write(force=True,**dict(last,task="検証の準備中",unit_total=520,unit_done=0,
                    run_elapsed=train_wall,eta=(len(runs)-1-i)*(p.eval_seconds+(0 if review else STEPS/trained["steps_s"])),
                    total=(i+1)*STEPS))
            report=evaluate(run,p,root=result,out=output/run,work=work,observation=observation,review=review,reward=reward,loss_id=lid,gamma=gamma,temporal=temporal,lr_id=lr_id)
            elapsed=perf_counter()-t0
            record=dict(**trained,**report,wall_s=elapsed,train_wall_s=train_wall,resources=train_usage,
                        started=time()-elapsed,
                        full_resources=usage(p.samples),finished=time())
            save(output/run/"done.json",record)
            print(datetime.now(),record,flush=True)
            states[run]="完了"
            p.write(force=True,task=f"{run} 完了",remaining=0,run_elapsed=elapsed)
        failed=[read(result/k/"nonfinite.json") for k in runs if states[k]=="非有限値"]
        p.write(force=True,state="完了",task=f"全{len(runs)}ラン終了　非有限値 {len(failed)}件",
                total=len(runs)*STEPS-sum(STEPS-r["step"] for r in failed),eta=0,remaining=0)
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
