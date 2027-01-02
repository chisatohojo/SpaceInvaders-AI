"""Separate stage clocks, bounded resource telemetry, durable counters."""
from datetime import datetime
import csv
import time
from phase20.common import read,save,resources
from phase210.progress import Counters,JST
from phase27.progress import Progress as Clock,commit_free,low
from . import WORK,RUNS,ALL,LIMIT,TOTAL,condition,spec,METHODS,MILESTONES

# Budget from measured throughput of the previous experiment. Stages are
# monotonic fractions of workflow; individual ETA uses actual current speed.
PLAN=dict(train=(0,.62,29000),validation=(.62,.65,1250),evaluation=(.65,.8,6800),
          verification=(.8,.91,5200),analysis=(.91,.96,2100),audit=(.96,.99,1100),
          finish=(.99,1,300))


class Progress(Clock):
    def __init__(self,resume=False,work=WORK,formal=False):
        self.work=work
        self.status=work/"progress.json"
        self.formal=formal
        prev=read(self.status,{}) if resume else {}
        super().__init__(resume)
        self.counters=Counters()
        self.pressure=None
        self.group="train"
        self.last_tick=time.time()
        self.high=prev.get("total",0) if formal else 0
        self.data.update(phase="2.15",states=prev.get("states",dict.fromkeys(RUNS,"待機中")),
            total=self.high,cumulative=240000000+self.high,task="準備",overall=prev.get("overall",0.))

    def write(self,force=False,**fields):
        d=self.data
        now=time.time()
        if not force and now-self.last<1:
            return
        d.update(fields)
        run=d.get("run","")
        m=condition(run)
        d.update(method=m if m in METHODS else "",width=spec(m)["width"] if m in METHODS else None,
                 parameters=spec(m)["parameters"] if m in METHODS else None)
        if self.formal:
            n=d["total"]
            self.high=max(n,self.high)
            if self.group=="train" and n in MILESTONES and d.get("step")==5000000:
                path=self.work/f"milestone_{n}.json"
                if not path.exists():
                    save(path,dict(total=n,run=run,cumulative=240000000+n,
                                    jst=datetime.now(JST).isoformat(timespec="milliseconds")))
            d.update(cumulative=240000000+self.high,group=self.group)
            start,end,cost=PLAN[self.group]
            if self.group=="train":
                frac=n/TOTAL
                remain=(TOTAL-n)/d["speed"] if d.get("speed") else None
            else:
                frac=(d["index"]+d["unit_done"]/max(1,d["unit_total"]))/d["units"]
                remain=(d["remaining"] if d.get("remaining") is not None else cost/d["units"])+(
                    d["units"]-1-d["index"])*cost/d["units"]
            d["overall"]=max(d.get("overall",0),min(.9999,start+(end-start)*frac))
            d["eta"]=None if remain is None else remain+sum(v[2] for v in PLAN.values() if v[0]>=end)
            if d.get("state")=="完了":
                d.update(overall=1.,eta=0,remaining=0)
        elif d.get("trial"):
            d.update(remaining=(d["trial"]-d["step"])/max(1,d.get("speed",0)),
                     overall=(d["trial_index"]+d["step"]/d["trial"])/d["trial_count"])
            d["eta"]=d["remaining"]+sum(d["trial_later"])/max(d.get("speed",0),1)
        elif d.get("analysis"):
            d["overall"]=(d["index"]+d["unit_done"]/max(1,d["unit_total"]))/d["units"]
        self.last=now
        sample=dict(resources(),commit=commit_free())
        self.samples.append(sample)
        counters=self.counters.sample()
        d.update(sample,updated=now,elapsed=now-self.start,**counters)
        low_commit=sample["commit"] is not None and sample["commit"]<4096
        self.pressure=(self.pressure or now) if low_commit else None
        if d["state"]=="実行中" and (low(sample) or (self.work/"pause").exists() or
                (self.pressure and now-self.pressure>=120)):
            d["stop_reason"]="手動停止" if (self.work/"pause").exists() else "RAM・コミット・ディスク安全基準"
            self.pause=True
        save(self.status,d)
        path=self.work/("resources.csv" if self.formal else "pre_resources.csv")
        record=dict(time=now,group=self.group,**{k:d.get(k) for k in ("run","task","step","total","speed")},**sample,**counters)
        first=not path.exists()
        with path.open("a",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(record))
            if first:
                w.writeheader()
            w.writerow(record)
        if self.pause and d.get("analysis") and d["state"]=="実行中":
            raise InterruptedError(d["stop_reason"])

    def stage(self,index,units,run,task,n,group=None):
        self.t0=time.time()
        self.index,self.units=index,units
        if group:
            self.group=group
        self.write(force=True,analysis=True,run=run,seed=ALL.get(run),task=task,index=index,units=units,
            unit_done=0,unit_total=max(1,n),step=0,speed=None,eta=None,remaining=None,run_elapsed=0,
            **dict.fromkeys("mean_score high kills survival clear clear2 stage max_kills first_count cleared2_count playable third epsilon loss q mae clip_rate".split()))

    def tick(self,i):
        self.data["speed"]=i/max(.001,time.time()-self.t0)
        super().tick(i)
