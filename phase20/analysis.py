"""Rebuild comparative tables and representative traces without additional training."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
import numpy as np

from .common import RESULT, RUNS, STEPS, MARKS, read, save
from .evaluate import VAL, episode, save_trace, summary
from phase1.settings import SEEDS
from phase1.episodes import replay

METRICS = ["mean_score","std_game","kills","seconds","stage","clear1","clear2","clear3",
           "perfect_first","a0","a1","a2","a3","a4","a5","fire","left_move","right_move",
           "left_edge","right_edge","q","mc","gap"]


def table(name, data, root=RESULT):
    with (root/f"{name}.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def collect(runs, root=RESULT, observation="O1", rewards=None, history_length=1):
    """Audit inputs before pooling. A training seed, not a game, is the replicate."""
    formal,checkpoints,timing,allgames=[],[],[],[]
    for run in runs:
        directory=root/run
        done=read(directory/"done.json")
        episodes=read(directory/"episodes.json")
        history=read(directory/"history.json")
        assert done["steps"]==STEPS and done["updates"]==247500
        assert len(history)==100 and history[-1]["updates"]==247500
        assert all(g["seed"] in SEEDS["train"] for g in episodes)
        assert len({g["seed"] for g in episodes})==len(episodes)
        assert len(episodes)==done["episodes"]
        for step in MARKS:
            with np.load(directory/f"{step:07d}.npz",allow_pickle=False) as f:
                assert str(f.get("observation","O1"))==observation
                assert str(f.get("reward","R0"))==(rewards[run] if rewards else "R0")
                params=[f[key] for key in f if key.endswith((".weight",".bias"))]
                assert sum(w.size for w in params)=={"O1":33798+16384*(history_length-1),"O2":51206}[observation]
                assert all(np.isfinite(v).all() for v in params)
        if rewards and history_length==1:
            baseline=RESULT/("D1-"+run.split("-")[-1])
            for step in [0,10000]:
                with np.load(directory/f"{step:07d}.npz") as a,np.load(baseline/f"{step:07d}.npz") as b:
                    assert all(np.array_equal(a[k],b[k]) for k in b)
        elif run.startswith("D1"):
            other=root/run.replace("D1","D0")
            for step in [0,10000]:
                assert (directory/f"{step:07d}.npz").read_bytes()==(other/f"{step:07d}.npz").read_bytes()
        assert [x["step"] for x in history]==list(range(10000,STEPS+1,10000))
        timing.append(dict(run=run,seed=done["seed"],steps=done["steps"],updates=done["updates"],
                           train_s=done["train_s"],train_wall_s=done["train_wall_s"],
                           eval_s=done["eval_s"],wall_s=done["wall_s"],speed=done["steps_s"],
                           episodes=len(episodes),games=done["evaluated"],**done["resources"]))
        val=read(directory/"curve.json")
        best=max(val,key=lambda r:r["mean_score"])["step"]
        assert [x["step"] for x in val]==list(MARKS)
        assert best==done["best"]==read(directory/"selection.json")["best"]
        games=read(directory/"games.json")
        assert len(games)==done["evaluated"]==(390 if best==STEPS else 520)
        assert len({(g["step"],g["kind"],g["seed"]) for g in games})==len(games)
        for g in games:
            assert sum(g["counts"])==g["steps"]
            allgames.append(dict(run=run,**g))
        results=read(directory/"formal.json")
        for row in val+results:
            step,kind=row["step"],row["kind"]
            assert (directory/f"{step:07d}.npz").is_file()
            subset=[g for g in games if g["kind"]==kind and g["step"]==step]
            expected=VAL if kind=="V" else SEEDS[kind]
            assert [g["seed"] for g in subset]==list(expected)
            assert all(row[k]==v for k,v in summary(subset).items())
            if kind=="V":
                checkpoints.append(dict(run=run,**row,gap=row["q"]-row["mc"]))
        for role,step in [("Final",STEPS),("Best",best)]:
            for kind in "SL":
                row=next(r for r in results if r["kind"]==kind and r["step"]==step)
                formal.append(dict(run=run,role=role,**row,gap=row["q"]-row["mc"]))
    return formal,checkpoints,timing,allgames


def pool(rows):
    results=[]
    for role in ("Final","Best"):
        for kind in "SL":
            for algorithm in ("D0","D1"):
                part=[r for r in rows if r["run"].startswith(algorithm)
                      and r["role"]==role and r["kind"]==kind]
                if not part:
                    continue
                out=dict(algorithm=algorithm,role=role,kind=kind,training_seeds=len(part))
                for k in METRICS:
                    values=[r[k] for r in part]
                    out[k]=mean(values)
                    out[k+"_seed_sd"]=pstdev(values)
                out["max_score"]=max(x["max_score"] for x in part)
                out["within_game_sd_rms"]=mean(x["std_game"]**2 for x in part)**.5
                results.append(out)
    return results


def compare(groups):
    rows=[]
    for r in read(Path("research/evaluation/summary.json")):
        rows.append(dict(algorithm=r["model"],role="Baseline",kind=r["protocol"],
                         mean_score=r["mean_score"],seed_sd=None,game_sd=r["std"],best=r["best"],
                         kills=r["mean_kills"],seconds=r["mean_seconds"],stage=r["mean_stage"],
                         **{f"clear{i}":r[f"clear{i}_pct"]/100 for i in [1,2,3]}))
    for r in groups:
        rows.append(dict(algorithm=r["algorithm"],role=r["role"],kind=r["kind"],
                         mean_score=r["mean_score"],seed_sd=r["mean_score_seed_sd"],
                         game_sd=r["within_game_sd_rms"],best=r["max_score"],
                         **{k:r[k] for k in ["kills","seconds","stage","clear1","clear2","clear3"]}))
    return rows


def representatives(runs, games, root=RESULT, observation="O1", rewards=None, folder=None):
    folder=folder or (lambda run: root/run)
    # Tie order follows the order in which the pipeline executed the games.
    selections={}
    for run in runs:
        for key,g in read(folder(run)/"records.json").items():
            label="first"+key[-1] if key.startswith("clear") else "highest" if key=="score" else "longest"
            candidate=dict(g,run=run,kind="train")
            if rewards:
                candidate["reward"]=rewards[run]
            if label not in selections or (label in ("highest","longest") and
                                            g[key]>selections[label][key]):
                selections[label]=candidate
        for g in games:
            if g["run"]!=run:
                continue
            if (observation=="O2" or rewards) and g["kind"]!="V":
                for name in ["formal_most_kills"]+(["final_most_kills"] if g["step"]==STEPS else []):
                    if name not in selections or g["kills"]>selections[name]["kills"]:
                        selections[name]=g
            for label,key in (("highest","score"),("longest","seconds")):
                if label not in selections or g[key]>selections[label][key]:
                    selections[label]=g
                if g["kind"]!="V":
                    name="formal_"+label
                    if name not in selections or g[key]>selections[name][key]:
                        selections[name]=g
                    if g["step"]==STEPS:
                        name="final_"+label
                        if name not in selections or g[key]>selections[name][key]:
                            selections[name]=g
                        if g["clears"]:
                            selections.setdefault("final_first1",g)
            for i in (1,2,3):
                if g["clears"]>=i:
                    selections.setdefault("first"+str(i),g)
    report={}
    for label,g in selections.items():
        name=g["run"]
        model=None
        source=g
        if g["kind"]!="train":
            model=folder(name)/f'{g["step"]:07d}.npz'
            source=episode((model,g["step"],g["kind"],g["seed"]))
            assert (source["score"],source["counts"])==(g["score"],g["counts"])
        save_trace(root/"replays"/(label+".json"),source,name+" "+g["kind"],model,observation)
        report[label]={k:g[k] for k in ("run","kind","step","seed","score","kills","seconds","stage","clears")}
    save(root/"representatives.json",report)
    return report


def report():
    runs=[run for run in RUNS if (RESULT/run/"done.json").exists()]
    formal,checkpoints,timing,games=collect(runs)
    groups=pool(formal)
    table("models",formal)
    table("curves",checkpoints)
    table("timing",timing)
    table("groups",groups)
    table("comparison",compare(groups))
    save(RESULT/"summary.json",dict(groups=groups,models=formal,timing=timing,
                                   endings=Counter(x["reason"] for x in games)))
    if len(runs)==6:
        print(representatives(runs,games))
        for run in runs:
            for p in (RESULT/run/"replays").glob("*.json"):
                replay(p)
    from .plot import plots
    plots(checkpoints,runs)
    print(f"Validated {len(runs)} runs and {len(games)} evaluation episodes.")


if __name__=="__main__":
    report()
