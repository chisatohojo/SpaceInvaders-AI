import csv
import time
from datetime import datetime
from phase20.common import read,save
from phase210.progress import Progress as Parent,JST
from . import WORK,RUNS,ALL,LIMIT,condition

TOTAL=len(RUNS)*LIMIT


class Progress(Parent):
    base=210000000
    record_milestone=False

    def __init__(self,resume=False,work=WORK,formal=False):
        super().__init__(resume,work,formal)
        self.budget=(85*9+9*(60+90+170+25+30+380+25+660+4)+90+80+130+20+10+90+125)/.3
        self.event=read(work/"milestone.json",{})
        self.data.update(phase="2.14",states=dict.fromkeys(RUNS,"待機中"),cumulative=self.base+self.high_water)

    def write(self,force=False,**fields):
        d=self.data
        if self.formal and not d.get("analysis") and fields.get("total") in (15000000,TOTAL):
            n=fields["total"]
            event=self.work/f"milestone_{n}.json"
            if not event.exists():
                save(event,dict(jst=datetime.now(JST).isoformat(timespec="milliseconds"),run=d["run"],total=n,cumulative=self.base+n))
        run=fields.get("run",d.get("run",""))
        method=condition(run)
        fields.update(method=method if method in ("O1","O4-B","O4-X") else "",width=656 if method.startswith("O4") else 512 if method=="O1" else None)
        if d.get("trial") and fields.get("speed"):
            left=max(0,d["trial"]-fields["step"])
            fields.update(remaining=left/fields["speed"],eta=(left+40000*(2-d["trial_index"]))/fields["speed"])
        # Budget the remaining analysis from prior phase timings; replace the
        # active unit estimate with its actual throughput as soon as available.
        if self.formal and d.get("state")=="実行中" and "state" not in fields:
            plan=[85]*9+[60,90,170,25,30,380,25,660,4]*9+[90,80,130,20,10,90]
            trailing=[25,10,90]
            if fields.get("analysis",d.get("analysis")):
                done=fields.get("unit_done",d.get("unit_done",0))
                n=fields.get("unit_total",d.get("unit_total",1)) or 1
                work=trailing if self.units==3 else plan
                extra=0 if self.units==3 else sum(trailing)
                frac=done/max(n,1)
                fields["overall"]=1-(sum(work[self.index:])+extra-frac*work[self.index])/self.budget
                fields["eta"]=sum(work[self.index+1:])+extra+(
                    (fields.get("remaining") or 0) if done else work[self.index])
            else:
                fields["overall"]=.7*fields.get("total",d["total"])/TOTAL
                if fields.get("step")==0:
                    fields.update(**dict.fromkeys("speed mean_score high kills survival clear clear2 stage max_kills enter_count cleared2_count kpm epsilon loss q mae clip_rate".split()))
                if fields.get("eta") is not None:
                    fields["eta"]+=sum(plan)+sum(trailing)
            if "overall" in fields:
                fields["overall"]=max(d.get("overall",0),fields["overall"])
        if fields.get("state")=="完了" and self.formal:
            fields["overall"]=1.
        before=self.last
        super().write(force,**fields)
        if self.last!=before and d.get("analysis"):
            path=self.work/"analysis_resources.csv"
            rec=dict(time=self.last,**{k:d.get(k) for k in ("run","task","rss","cpu","available","commit","disk")},
                     **self.counters.sample())
            first=not path.exists()
            with path.open("a",encoding="utf8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rec))
                if first:
                    writer.writeheader()
                writer.writerow(rec)

    def stage(self,index,units,run,task,n):
        self.t0=time.time()
        self.index,self.units=index,units
        self.write(force=True,analysis=True,run=run,seed=ALL.get(run),step=LIMIT if run in ALL else 0,
                   task=task,index=index,units=units,
                   unit_done=0,unit_total=n,eta=None,remaining=None,run_elapsed=0,speed=None,
                   **dict.fromkeys("mean_score high kills survival clear clear2 stage max_kills enter_count cleared2_count kpm epsilon loss q mae clip_rate".split()))

    def tick(self,i):
        self.data["speed"]=i/max(.001,time.time()-self.t0)
        super().tick(i)
