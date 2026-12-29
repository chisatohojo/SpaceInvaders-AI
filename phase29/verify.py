"""Verify all final learners including unfinished episodes, without resuming optimization."""
from phase27.verify import audit,prior
from phase20.common import read,save
from . import RUNS,WORK,RESULT
from .learner import Learner


def main():
    rows=[]
    for run,seed in RUNS.items():
        item=audit(run,seed,work=WORK,result=RESULT,learner=Learner)
        done=read(RESULT/run/"done.json")
        for key in ("checkpoint_sha256","actions_sha256"):
            assert item[key]==done[key]
        rows.append(item)
    data=dict(runs=rows,prior_hashes_matched=prior(WORK),seed_scan=read(WORK/"seeds.json"))
    save(RESULT/"restart_audit.json",data)
    print(data)


if __name__=="__main__":
    main()
