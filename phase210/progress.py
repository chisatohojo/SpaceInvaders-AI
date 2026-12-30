"""One writer. Process totals and OS counters are read without touching other applications."""
import csv
import ctypes as ct
from datetime import datetime,timezone,timedelta
import os
import time
import psutil
from phase20.common import read,save
from phase27.progress import Progress as Clock,commit_free
from . import WORK,STATUS,RUNS,ALL,LIMIT,folder,ALPHA

JST=timezone(timedelta(hours=9))
BASE=90000000
TOTAL=len(RUNS)*LIMIT


class Counters:
    def __init__(self):
        self.handles={}
        self.proc=psutil.Process()
        self.last=None
        if os.name=="nt":
            pdh=ct.windll.pdh
            self.query=ct.c_void_p()
            if pdh.PdhOpenQueryW(None,0,ct.byref(self.query)):
                return
            for name,path in dict(mhz=r"\Processor Information(_Total)\Processor Frequency",
                 perf=r"\Processor Information(_Total)\% Processor Performance",
                 page_reads=r"\Memory\Page Reads/sec",pages_in=r"\Memory\Pages Input/sec",
                 page_use=r"\Paging File(_Total)\% Usage",read_mb=r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
                 write_mb=r"\PhysicalDisk(_Total)\Disk Write Bytes/sec").items():
                h=ct.c_void_p()
                if not pdh.PdhAddEnglishCounterW(self.query,path,0,ct.byref(h)):
                    self.handles[name]=h
            pdh.PdhCollectQueryData(self.query)

    def sample(self):
        class Value(ct.Structure):
            _fields_=[("status",ct.c_uint32),("value",ct.c_double)]
        data={}
        if self.handles:
            pdh=ct.windll.pdh
            pdh.PdhCollectQueryData(self.query)
            for name,h in self.handles.items():
                v=Value()
                ok=pdh.PdhGetFormattedCounterValue(h,0x200|0x8000,None,ct.byref(v))
                data[name]=None if ok or v.status>1 else v.value/(2**20 if name.endswith("_mb") else 1)
        if not data.get("mhz"):
            freq=psutil.cpu_freq()
            data["mhz"]=freq.current if freq else None
        times={}
        for p in (self.proc,*self.proc.children(recursive=True)):
            try:
                c=p.cpu_times()
                times[p.pid]=c.user+c.system
            except psutil.Error:
                pass
        now=time.monotonic()
        data["group_cpu"]=None
        if self.last:
            then,prev=self.last
            data["group_cpu"]=100*sum(v-prev.get(k,v) for k,v in times.items())/((now-then)*psutil.cpu_count())
        self.last=now,times
        return data


class Progress(Clock):
    base=BASE
    record_milestone=True
    def __init__(self,resume=False,work=WORK,formal=False):
        self.work=work
        self.status=work/"progress.json"
        self.formal=formal
        self.pressure=None
        self.counters=Counters()
        self.event=read(RESULT_EVENT,{}) if formal and self.record_milestone else {}
        super().__init__(resume)
        self.data.update(phase="2.10",states=dict.fromkeys(RUNS,"待機中"),task="準備中")
        self.high_water=read(self.status,{}).get("total",0) if resume else 0

    def write(self,force=False,**fields):
        if "total" in fields and not fields.get("analysis") and not self.data.get("analysis") and self.formal:
            self.high_water=max(self.high_water,fields["total"])
            if self.record_milestone and fields["total"]==10000000 and not self.event:
                self.event=dict(jst=datetime.now(JST).isoformat(timespec="milliseconds"),run=self.data["run"],
                                step=fields["step"],total=fields["total"],cumulative=100000000)
                save(RESULT_EVENT,self.event)
                force=True
        if self.formal:
            fields.update(cumulative=self.base+self.high_water,milestone=self.event.get("jst"))
        prev=self.last
        super().write(force,**fields)
        if self.last==prev:
            return
        d=self.data
        low=d["commit"] is not None and d["commit"]<4096
        self.pressure=(self.pressure or self.last) if low else None
        if self.pressure and self.last-self.pressure>=120 and d["state"]=="実行中":
            self.pause=True
            if d.get("analysis"):
                raise InterruptedError("Commit reserve below 4 GiB for 120s")
        if not d.get("analysis"):
            r=dict(time=self.last,**{k:d.get(k) for k in ("run","step","speed","rss","cpu","available","commit","disk")},
                   **self.counters.sample())
            r["other_cpu"]=max(0,r["cpu"]-r["group_cpu"]) if r["group_cpu"] is not None else None
            path=self.work/"resources.csv"
            first=not path.exists()
            with path.open("a",encoding="utf8",newline="") as out:
                writer=csv.DictWriter(out,fieldnames=list(r))
                if first:
                    writer.writeheader()
                writer.writerow(r)

    def stage(self,index,units,run,task,n):
        self.t0=time.time()
        self.index=index
        self.units=units
        fields=read(folder(run)/"history.json",[{}])[-1] if run in ALL else {}
        if self.formal:
            self.high_water=TOTAL
        self.write(force=True,**dict(fields,analysis=True,run=run,seed=ALL.get(run),step=LIMIT,
            index=index,units=units,unit_done=0,unit_total=n,total=TOTAL,
            **{k:fields.get(k) for k in ("per_beta","priority_mean","priority_max","is_mean","effective")},
            alpha=ALPHA.get(run[3:5]),eta=None,remaining=None,run_elapsed=0,task=task))


from . import RESULT
RESULT_EVENT=RESULT/"hundred_million.json"
