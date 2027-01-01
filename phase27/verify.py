"""Local audit of the final resumable learner. No updates or new episodes."""
from collections import deque
import gc
from . import BASE,LIMIT,RUNS,CONFIG,RESULT,WORK,OLD_WORK,MARKS,digest,model
from phase20.common import read,save


def prior(work=WORK):
    from pathlib import Path
    before=read(work/"prior.json")
    if before is None:
        return None
    changed=[name for name,sha in before.items() if not Path(name).is_file() or digest(Path(name))!=sha]
    if changed:
        raise RuntimeError(f"Prior asset mismatch {changed[:3]}")
    return len(before)


def audit(run,seed,*,work=WORK,result=RESULT,learner=None,env_config=None):
    import numpy as np
    import torch
    from phase1.env import Invaders
    from phase1.settings import Config
    from phase20.train import load_checkpoint
    from phase25.history import initial,advance
    from phase26.learner import ScheduledAgent
    path=work/(run+".pt")
    a=(learner or ScheduledAgent)(seed,16,"LR1")
    if learner is None:
        a.config=CONFIG
    meta=load_checkpoint(a,path)
    assert a.steps==LIMIT and a.updates==(LIMIT-10000)//4 and a.lr==.00005
    assert a.actions==(work/run/"train.actions").read_bytes()
    if learner is None:
        assert a.actions[:BASE]==(OLD_WORK/run/"train.actions").read_bytes()
    assert a.buffer.total+len(a.pending)==LIMIT and a.buffer.capacity==100000
    assert meta["games"]==read(result/run/"episodes.json")
    with np.load(result/run/f"{LIMIT:07d}.npz") as last:
        for name,t in a.online.state_dict().items():
            assert np.array_equal(last[name],t.numpy())
            assert torch.equal(t,a.target.state_dict()[name])
    for param in a.online.parameters():
        state=a.optimizer.state[param]
        assert state["step"].item()==a.updates
        for key in ("exp_avg","exp_avg_sq"):
            assert torch.isfinite(state[key]).all()
    for i,(game_seed,prefix) in enumerate(zip(meta["seeds"],meta["prefixes"],strict=True)):
        assert list(a.actions[LIMIT-16*len(prefix)+i:LIMIT:16])==prefix
        env=Invaders(env_config or Config())
        try:
            obs,_=env.reset(seed=game_seed)
            history=initial(obs,4)
            pending=deque(maxlen=2)
            for act in prefix:
                obs,reward,term,trunc,_=env.step(act)
                assert not (term or trunc)
                pending.append((history,act,reward))
                history=advance(history,obs)
            if env_config is not None:
                assert a.lost[i]==env.losses and len(pending)==len(a.pending.queues[i])
            assert np.array_equal(history,a.history[i]) and np.array_equal(obs,meta["obs"][i])
            for x,y in zip(pending,a.pending.queues[i],strict=True):
                assert np.array_equal(x[0],y[0]) and x[1:]==y[1:]
        finally:
            env.close()
    return dict(run=run,steps=a.steps,updates=a.updates,checkpoint_sha256=digest(path),
                actions_sha256=digest(work/run/"train.actions"),reconstructed_lanes=len(meta["seeds"]),
                pending=len(a.pending),confirmed=a.buffer.total,models=len(MARKS),
                online_target_snapshot_equal=True,adam_verified=True)


def main():
    rows=[]
    for run,seed in RUNS.items():
        rows.append(audit(run,seed))
        gc.collect()
    result=dict(runs=rows,prior_hashes_matched=prior())
    save(RESULT/"restart_audit.json",result)
    print(result)


if __name__=="__main__":
    main()
