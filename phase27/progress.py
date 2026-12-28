"""Training and post-processing clocks use separate denominators."""
import ctypes
import os
import time
from statistics import mean
from phase20.common import resources,usage,save,read
from . import RUNS,WORK,STATUS,RESULT,BASE,EXTRA,LIMIT


def commit_free():
    # Windows PERFORMANCE_INFORMATION reports committed pages system-wide.
    if os.name!="nt":
        return None
    class Info(ctypes.Structure):
        _fields_=[("cb",ctypes.c_uint32),("total",ctypes.c_size_t),("limit",ctypes.c_size_t),
                  ("rest",ctypes.c_size_t*7),("page",ctypes.c_size_t),("counts",ctypes.c_uint32*3)]
    data=Info()
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(data),ctypes.sizeof(data)):
        raise ctypes.WinError()
    return (data.limit-data.total)*data.page/2**20


def low(s):
    return (s["disk"]<2 or s["available"]<256 or
            (s["commit"] is not None and s["commit"]<640))


def stats(samples):
    return dict(usage(samples),samples=len(samples),commit_min=min((r["commit"] for r in samples
                if r["commit"] is not None),default=None))


class Progress:
    eval_seconds=0
    status=STATUS
    work=WORK
    def __init__(self,resume=False):
        prev=read(self.status,{}) if resume else {}
        self.start=time.time()-prev.get("elapsed",0)
        self.data=dict(phase="2.7",states=dict.fromkeys(RUNS,"待機中"),state="実行中",
                       task="再開データの照合",run="",step=0,total=0,lr=.00005,pid=os.getpid())
        self.last=0
        self.pause=False
        self.samples=[]

    def write(self,force=False,**fields):
        now=time.time()
        self.data.update(fields)
        if not force and now-self.last<1:
            return
        self.last=now
        sample=dict(resources(),commit=commit_free())
        self.samples.append(sample)
        d=self.data
        if d["phase"]=="2.7" and not d.get("analysis") and d["state"]=="実行中" and "step" in fields:
            d["task"]="再現性検証　98万 → 100万手" if d["step"]<=BASE else "追加学習　100万 → 500万手"
            if d["step"]<=BASE:
                d["run_elapsed"]=now-getattr(self,"run_start",now)
        d.update(sample,updated=now,elapsed=now-self.start)
        save(self.status,d)
        if d["state"]=="実行中":
            self.pause=low(sample) or (self.work/"pause").exists()
            if self.pause and d.get("analysis"):
                raise InterruptedError("Low resources or manual pause")

    def stage(self,index,units,run,task,n):
        self.t0=time.time()
        self.index=index
        self.units=units
        fields=read(RESULT/run/"history.json",[{}])[-1] if run in RUNS else {}
        self.write(force=True,**dict(fields,analysis=True,run=run,seed=RUNS.get(run),step=LIMIT,
                   index=index,units=units,unit_done=0,unit_total=n,total=len(RUNS)*EXTRA,
                   eta=None,remaining=None,run_elapsed=0,task=task))

    def tick(self,i):
        elapsed=time.time()-self.t0
        n=self.data["unit_total"]
        remains=elapsed*(n-i)/max(1,i)
        self.write(force=i==n,unit_done=i,run_elapsed=elapsed,remaining=remains,
                   eta=remains+(self.units-self.index-1)*elapsed*n/max(i,1))

    def batch(self,pool,fn,jobs):
        out=[]
        for i,x in enumerate(pool.imap(fn,jobs,chunksize=2),1):
            out.append(x)
            self.tick(i)
        return out
