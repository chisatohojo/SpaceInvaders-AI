"""Use actual chosen trajectories. Sample all six actions at every independent L decision."""
from itertools import groupby
from multiprocessing import get_context
import numpy as np
from phase1.env import Invaders
from phase20.analysis import table
from phase20.common import read,save
from phase20.evaluate import weights,qvalues
from phase25.history import initial,advance
from . import ALL,WORK,RESULT,LIMIT,model


def replay(job):
    run,g,actions=job
    net=weights(model(run,g["step"]))
    env=Invaders()
    data=np.empty((len(actions),6),np.float32)
    try:
        state=initial(env.reset(seed=g["seed"])[0],4)
        for i,action in enumerate(actions):
            data[i]=qvalues(net,state)
            assert data[i].argmax()==int(action)
            state=advance(state,env.step(int(action))[0])
        assert env.score==g["score"] and env.done
        return data
    finally:
        env.close()


def summarize(blocks,key):
    q=np.concatenate(blocks)
    v=q.mean(axis=1)
    values={"Q":q,"V" if key["condition"].startswith("M1") else "mean_Q":v,
            "centered":q-v[:,None],"greedy":q.max(axis=1)}
    for metric,array in values.items():
        p=np.percentile(array,[5,25,50,75,95]).tolist()
        yield dict(**key,metric=metric,n=array.size,mean=float(array.mean(dtype=float)),sd=float(array.std(dtype=float)),
                   **dict(zip(("p05","p25","median","p75","p95"),p)))


def main():
    from .progress import Progress
    p=Progress(True,formal=True)
    p.data["states"]=dict.fromkeys(p.data["states"],"完了")
    rows=[]
    with get_context("spawn").Pool(4) as pool:
        for i,(condition,group) in enumerate(groupby(ALL,lambda run:run[:5])):
            runs=list(group)
            for j,role in enumerate(("Final","Best")):
                jobs=[]
                for r in runs:
                    step=LIMIT if j==0 else read(RESULT/r/"selection.json")["best"]
                    games=read(RESULT/r/"games.json")
                    moves=read(WORK/r/"moves.json")
                    jobs.extend((r,g,m) for g,m in zip(games,moves,strict=True) if g["kind"]=="L" and
                                g["dataset"]=="independent" and g["step"]==step)
                assert len(jobs)==300
                p.stage(i*2+j,12,condition,"行動価値分布の再検算　独立L "+role,len(jobs))
                blocks=p.batch(pool,replay,jobs)
                for k,run in enumerate(runs+["all"]):
                    part=blocks if k==3 else blocks[k*100:(k+1)*100]
                    rows.extend(summarize(part,dict(condition=condition,run=run,role=role)))
    table("quantiles",rows,RESULT)
    save(RESULT/"quantiles.json",rows)
    p.write(force=True,state="完了",task="行動価値分布の再検算完了")


if __name__=="__main__":
    main()
