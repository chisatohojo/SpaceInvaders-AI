import time
from phase20.common import read
from phase27.progress import Progress as Clock
from . import WORK,STATUS,RUNS,ALL,LIMIT,folder


class Progress(Clock):
    status=STATUS
    work=WORK

    def __init__(self,resume=False,work=WORK):
        self.work=work
        self.status=work/"progress.json"
        super().__init__(resume)
        self.data.update(phase="2.9",states=dict.fromkeys(RUNS,"待機中"),task="準備中")

    def stage(self,index,units,run,task,n):
        self.t0=time.time()
        self.index=index
        self.units=units
        fields=read(folder(run)/"history.json",[{}])[-1] if run in ALL else {}
        self.write(force=True,**dict(fields,analysis=True,run=run,seed=ALL.get(run),step=LIMIT,
                   index=index,units=units,unit_done=0,unit_total=n,total=len(RUNS)*LIMIT,
                   **{k:fields.get(k) for k in ("alpha","per_beta","priority_mean","priority_max","is_mean")},
                   v=fields.get("v"),adv_sd=fields.get("adv_sd"),
                   eta=None,remaining=None,run_elapsed=0,task=task))
