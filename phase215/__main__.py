"""Run a fixed experiment under the shared project lock. No implicit training on review."""
import argparse
import csv
from datetime import datetime
import gc
import signal
import time
from phase20.common import read,save,resources
from phase20.__main__ import exclusive
from phase210.progress import JST
from . import CONFIG,WORK,RESULT,RUNS,TOTAL
from .progress import Progress


def telemetry():
    from collections import Counter
    sums=Counter()
    peak={}
    floor={}
    start=last=None
    times=Counter()
    n=0
    with (WORK/"resources.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            n+=1
            t=float(row["time"])
            start=start or t
            if last:
                times[previous]+=t-last
            previous=row["group"]
            last=t
            for k in ("cpu","available","disk","rss","commit","page_reads","pages_in","read_mb","write_mb","group_cpu"):
                if row[k]:
                    x=float(row[k])
                    sums[k]+=x
                    peak[k]=max(x,peak.get(k,x))
                    floor[k]=min(x,floor.get(k,x))
    save(RESULT/"resources.json",dict(samples=n,minimum=floor,maximum=peak,
        means={k:v/n for k,v in sums.items()},elapsed_s=last-start,wall_s=times,
        start_jst=datetime.fromtimestamp(start,JST).isoformat(),end_jst=datetime.fromtimestamp(last,JST).isoformat(),
        released=resources()))


def post(p):
    from .inspect import diagnostics
    from .analysis import aggregate
    from .transfer import summarize
    from .counter import branches
    from .gallery import gallery
    from .figures import plots
    from .audit import verify
    total=diagnostics(p)
    p.stage(total-5,total,"全12ラン","集計・対応差・区間推定",13,"analysis")
    aggregate(p)
    p.tick(13)
    p.stage(total-4,total,"移行","旧判定とビット変化の比較",1,"analysis")
    records=summarize()
    p.tick(1)
    branches(p)
    p.stage(total-2,total,"代表","代表リプレイと同一seed比較",13,"analysis")
    gallery(p,records)
    p.stage(total-1,total,"図表","集計値とSVG座標の照合",1,"analysis")
    plots()
    p.tick(1)
    gc.collect()
    verify(p)
    p.stage(0,1,"最終確認","集計・再現性監査・資産照合を記録",1,"finish")
    telemetry()
    p.tick(1)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=("train","resume","evaluate"))
    cmd=ap.parse_args().command
    with exclusive(WORK):
        if not __debug__ or read(RESULT/"config.json")!=CONFIG:
            raise ValueError("Unverified settings or disabled assertions")
        path=WORK/"started.json"
        if cmd=="train":
            if path.exists() or any(WORK.glob("*.pt")) or any((RESULT/r).exists() for r in RUNS):
                raise FileExistsError("Use resume_phase215.bat")
            if not read(RESULT/"tests.json") or not read(RESULT/"pilot.json") or read(RESULT/"seeds.json")["conflicts"]:
                raise ValueError("Incomplete preflight")
            save(path,CONFIG)
        elif cmd=="resume" and read(path)!=CONFIG:
            raise ValueError("Missing or wrong Phase 2.15 checkpoint")
        if cmd!="evaluate" and (WORK/"finished.json").exists():
            raise FileExistsError("Completed Phase 2.15")
        if cmd=="evaluate" and not (RESULT/"counts.json").exists():
            raise ValueError("Evaluation not complete")
        p=Progress(cmd=="resume",formal=True)
        if cmd=="train" and not (WORK/"viewer.started").exists():
            from phase25.gui import launch
            launch()
            (WORK/"viewer.started").touch()
        try:
            if cmd!="evaluate":
                from .training import training
                def pause(*_):
                    p.pause=True
                    p.data["stop_reason"]="中断要求"
                previous=signal.signal(signal.SIGINT,pause)
                try:
                    training(p,cmd=="resume")
                finally:
                    signal.signal(signal.SIGINT,previous)
                gc.collect()
            p.high=TOTAL
            p.data.update(total=TOTAL,states=dict.fromkeys(RUNS,"完了"))
            from .evaluate import evaluate
            if cmd=="evaluate":
                evaluate(p,review=True,renew=True)
            else:
                evaluate(p)
                evaluate(p,review=True)
                post(p)
                save(WORK/"finished.json",dict(end=datetime.now(JST).isoformat()))
            p.write(force=True,state="完了",task="再評価照合完了" if cmd=="evaluate" else "学習・評価・分析・監査完了",eta=0,remaining=0)
        except BaseException as ex:
            state="中断" if isinstance(ex,(KeyboardInterrupt,InterruptedError,MemoryError)) else "異常終了"
            run=p.data.get("run")
            if run in RUNS and not p.data.get("analysis"):
                p.data["states"][run]=state
            p.write(force=True,state=state,task=f"{state} {str(ex)[:42]}",resume="resume_phase215.bat")
            save(WORK/f"stop_{int(time.time())}.json",p.data)
            raise


if __name__=="__main__":
    main()
