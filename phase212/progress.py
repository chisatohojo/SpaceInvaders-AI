import time
from phase20.common import read
from phase210.progress import Progress as Parent
from . import RUNS,WORK,ALL,folder,LIMIT,TARGET


class Progress(Parent):
    base=150000000
    record_milestone=False

    def __init__(self,resume=False,work=WORK,formal=False):
        super().__init__(resume,work,formal)
        self.data.update(phase="2.12",states=dict.fromkeys(RUNS,"待機中"))

    def stage(self,index,units,run,task,n):
        self.t0=time.time()
        self.index=index
        self.units=units
        fields=read(folder(run)/"history.json",[{}])[-1] if run in ALL else {}
        self.high_water=len(RUNS)*LIMIT
        self.write(force=True,**dict(fields,analysis=True,run=run,seed=ALL.get(run),step=LIMIT,
            index=index,units=units,unit_done=0,unit_total=n,total=self.high_water,
            **{k:fields.get(k) for k in ("late_count","stock","observed","lift","shortage","reuse","max_reuse","multiplier","zero_rate","current_goal")},
            replay_id=run[3:5] if run in ALL else "",late_target=TARGET.get(run[3:5]),
            eta=None,remaining=None,run_elapsed=0,task=task))
