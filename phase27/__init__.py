"""LR1 continuation from an authenticated local Phase 2.6 checkpoint."""
from pathlib import Path
from hashlib import sha256
from phase20.common import STEPS as BASE, MARKS as OLD_MARKS, read, save
from phase26 import RUNS as OLD_RUNS, config, WORK as OLD_WORK, RESULT as OLD_RESULT

WORK=Path("outputs/phase27")
RESULT=Path("research/phase27")
STATUS=WORK/"progress.json"
RUNS={k:v for k,v in OLD_RUNS.items() if "LR1" in k}
LIMIT=5_000_000
EXTRA=LIMIT-BASE
MARKS=(*OLD_MARKS,*range(BASE+100000,LIMIT+1,100000))
MILLIONS=tuple(range(BASE,LIMIT+1,BASE))
INDEPENDENT={"S":range(47100000,47100100),"L":range(47200000,47200100)}
CONFIG=dict(config("LR1"),steps=LIMIT,marks=list(MARKS),runs=RUNS,baseline="phase26 LR1",
            evaluation_runs=RUNS,roles=[*MILLIONS,"Best"],parallel=16,device="cpu",
            independent={k:[v.start,v.stop-1] for k,v in INDEPENDENT.items()},
            checkpoint_interval=20000,source_commit="61cbbbf94e8c66fecef0bd6e799787ece34d619e")
CONFIG.pop("common_states")


def digest(path):
    with path.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def model(run,step):
    return RESULT/run/f"{step:07d}.npz"


class Extension:
    limit=LIMIT
    marks=MARKS
    config=CONFIG

    def source(self,run):
        return WORK/"source"/(run+".pt")

    def prepare(self,run):
        import shutil
        ref=OLD_WORK/(run+".pt")
        target=self.source(run)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            tmp=target.with_suffix(".tmp")
            shutil.copyfile(ref,tmp)
            tmp.replace(target)
        if digest(target)!=digest(ref):
            raise ValueError("Original and continuation checkpoints differ")
        for mark in OLD_MARKS[:-1]:
            dst=model(run,mark)
            dst.parent.mkdir(parents=True,exist_ok=True)
            src=OLD_RESULT/run/dst.name
            if not dst.exists():
                shutil.copyfile(src,dst)
            if digest(src)!=digest(dst):
                raise ValueError("Inconsistent baseline snapshot")

    def check_start(self,a,meta):
        run=meta["run"]
        if a.steps<980000 or a.steps>LIMIT or a.updates!=(a.steps-10000)//4:
            raise ValueError("Invalid continuation counters")
        if a.steps>=BASE and not (RESULT/run/"prefix.json").exists():
            raise ValueError("Missing verified baseline")
        if a.steps<BASE:
            if a.actions!=(OLD_WORK/run/"train.actions").read_bytes()[:a.steps]:
                raise ValueError("Source actions differ")
            meta.setdefault("source_elapsed",meta["elapsed"])
        if len(a.pending.queues)!=16 or a.history.shape!=(16,512) or a.lr!=.00005:
            raise ValueError("Invalid optimizer or history")

    def verify(self,a,meta):
        import numpy as np
        run=meta["run"]
        ref=OLD_RESULT/run
        dst=model(run,BASE)
        with np.load(dst) as x,np.load(ref/dst.name) as y:
            if set(x.files)!=set(y.files) or any(not np.array_equal(x[k],y[k]) for k in x.files):
                raise RuntimeError("Phase 2.6 Final weights differ")
        ignore={"eta","remaining","run_elapsed","speed","total","clear2"}
        def stable(rows):
            return [{k:v for k,v in r.items() if k not in ignore} for r in rows]
        checks=dict(actions=a.actions==(OLD_WORK/run/"train.actions").read_bytes(),
                    episodes=meta["games"]==read(ref/"episodes.json"),
                    history=stable(meta["history"])==stable(read(ref/"history.json")),
                    updates=a.samples==read(ref/"updates.json"),
                    td=meta["td"]==read(ref/"td.json"),records=meta["records"]==read(ref/"records.json"))
        if not all(checks.values()):
            raise RuntimeError(f"Baseline mismatch {checks}")
        meta["baseline_elapsed"]=meta["history"][-1]["run_elapsed"]
        save(RESULT/run/"prefix.json",dict(run=run,source_sha256=digest(self.source(run)),
             actions_sha256=sha256(a.actions).hexdigest(),weights_equal=True,checks=checks,
             games=len(meta["games"]),steps=a.steps,updates=a.updates,**a.counts(),
             reconstruction_s=meta["baseline_elapsed"]-meta["source_elapsed"]))

    def timing(self,f,meta,offset):
        step=f["step"]
        speed=max(f["speed"],1)
        index=offset//LIMIT
        f["total"]=index*EXTRA+max(0,step-BASE)
        f["eta"]=(LIMIT-step+(len(RUNS)-index-1)*(LIMIT-980000))/speed
        f["run_elapsed"]-=meta.get("baseline_elapsed",meta["source_elapsed"])
        games=meta["games"][-100:]
        f["clear2"]=sum(g["clears"]>=2 for g in games)/len(games)
        # Baseline history uses the previous run's clock. Keep its elapsed field comparable.
        if step<=BASE:
            f["run_elapsed"]+=meta["source_elapsed"]

    def suspend(self,a,meta,path):
        import shutil
        import torch
        from phase20.common import atomic
        if shutil.disk_usage(".").free>1024**3:
            atomic(path,lambda f:torch.save(dict(agent=a.state(),meta=meta,config=self.config),f))
        raise InterruptedError("Resource reserve or manual pause. Resume from the latest atomic checkpoint.")
