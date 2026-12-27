"""Offline measurement of O2. No data collected here is passed to the learner."""
import numpy as np

from phase1.env import Invaders, structured
from phase1.settings import Config
from phase20.common import read, save
from . import RESULT


def measure(replays=()):
    env=Invaders(Config(observation="O2"))
    rng=np.random.default_rng(73)
    ranges=[]
    signals=[]
    games=[(19050100+i,rng.integers(6,size=15000)) for i in range(8)]
    for p in replays:
        trace=read(p)
        assert trace["config"]["observation"]=="O2"
        games.append((trace["seed"],trace["actions"]))
    for seed,actions in games:
        obs,_=env.reset(seed=seed)
        for action in [*actions,None]:
            r=env.ram
            assert obs.shape==(264,) and obs.dtype==np.float32
            assert np.array_equal(obs,structured(r,env.lives,env.stage))
            assert np.all((obs>=0)&(obs<=1))
            ranges.append(obs)
            signals.append([*r[[28,26,16,17,83,81,84,82,87,85]].tolist(),env.lives,env.stage])
            if action is None or env.done:
                break
            obs,*_=env.step(action)
    env.close()
    data=np.stack(ranges)
    raw=np.array(signals)
    idle={}
    for name,x in [("enemy1",4),("enemy2",6),("own",8)]:
        mask=raw[:,x+1]==246
        idle[name]=dict(count=int(mask.sum()),x_min=int(raw[mask,x].min()),x_max=int(raw[mask,x].max()),
                        y_other=sorted(set(raw[~mask,x+1].tolist())))
    return dict(seeds=[s for s,_ in games],count=len(data),min=data.min(0).tolist(),max=data.max(0).tolist(),
                fields="playerX formationX drop remaining enemy1X enemy1Y enemy2X enemy2Y shotX shotY lives stage".split(),
                raw_min=raw.min(0).tolist(),raw_max=raw.max(0).tolist(),idle=idle)


if __name__=="__main__":
    files=sorted((RESULT/"replays").glob("*.json"))
    data=measure(files)
    save(RESULT/"ranges.json",data)
    print(data["count"],data["raw_min"],data["raw_max"])
    for key,d in data["idle"].items():
        print(key,d["count"],d["x_min"],d["x_max"],min(d["y_other"]),max(d["y_other"]))
