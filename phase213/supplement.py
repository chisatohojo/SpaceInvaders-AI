"""Check incomplete training episodes, exact end frames and rates independently of selection."""
import csv
from datetime import datetime
from statistics import mean
from phase20.analysis import table
from phase20.common import read,save
from phase210.progress import JST
from phase29.playback import Playback
from phase1.env import Invaders
from phase1.settings import Config
from phase28 import WORK as PRIOR
from . import WORK,RESULT,RUNS,ALL,LIMIT,folder,reward,cost
from .analysis import wilson
from .progress import Progress,TOTAL


def training_rows(run):
    root=folder(run)
    buf=((WORK/run if run in RUNS else PRIOR/root.name)/"train.actions").read_bytes()
    last=[0]*16
    seeds=list(range(ALL[run],ALL[run]+16))
    games=read(root/"episodes.json")
    if run not in RUNS:
        for g,s in zip(games,read(RESULT/run/"training_detail.json"),strict=True):
            assert g["seed"]==s["seed"]
            g.update(s)
    for g in games:
        lane=(g["seed"]-ALL[run])%16
        assert seeds[lane]==g["seed"] and g["decisions"]*16==g["step"]-last[lane]
        last[lane]=g["step"]
        seeds[lane]+=16
    partial=[]
    for i,start in enumerate(last):
        e=Invaders(Config(reward=reward(run),life_penalty=cost(run)))
        e.reset(seed=seeds[i])
        late=0
        actions=buf[start+i::16]
        for a in actions:
            late+=int(e.stage==2 and 1<=e.remaining<=6)
            e.step(a)
        assert not e.done
        partial.append(dict(seed=seeds[i],decisions=len(actions),score=e.score,clears=e.clears,
                            stage=e.stage,reached_late2=int(e.kills>=66),late2=late,losses=e.losses))
        e.close()
    total=games+partial
    assert sum(g["decisions"] for g in total)==LIMIT
    losses=sum(g["losses"] for g in total)
    if run in RUNS:
        assert losses==read(root/"done.json")["total_lost"]
    return dict(run=run,completed=len(games),pending_decisions=sum(g["decisions"] for g in partial),
                first=sum(g["clears"]>0 for g in total),entered=sum(g["stage"]>=2 for g in total),
                late=sum(g["reached_late2"] for g in total),late_decisions=sum(g["late2"] for g in total),
                clear2=sum(g["clears"]>=2 for g in total),losses=losses,penalty=losses*cost(run))


def frames():
    t=Playback(RESULT/"replays/follow_deepest.json")
    d=read(RESULT/"deepest.json")
    assert t.frames==round(60*d["seconds"])
    rows=[]
    for frame in range(t.jumps()["s2_6"]-4,t.frames+1):
        t.seek(frame)
        r=t.ale.getRAM().tolist()
        rows.append(dict(frame=frame,decision=t.index+1,action=t.action,score=t.score,lives=t.ale.lives(),
                         stage=t.stage,kills=t.kills,left=t.left,x=t.x,marker42=r[42],enemy1_x=r[83],
                         enemy1_y=r[81],enemy2_x=r[84],enemy2_y=r[82],projectile_y=r[85],out_frames=t.out_frames))
    table("last_frames",rows,RESULT)
    return t.jumps()


def resources():
    # Include the interrupted attempt. The first new run starts after the pilots.
    logs=[]
    for f in ("resources","analysis_resources"):
        with (WORK/(f+".csv")).open(encoding="utf8") as stream:
            logs.extend(csv.DictReader(stream))
    logs.sort(key=lambda x:float(x["time"]))
    start=(WORK/"started.json").stat().st_mtime
    stop=read(RESULT/"resources.json")["elapsed"]
    end=next(float(x["time"]) for x in logs if x.get("task")=="復元・再評価・集計・旧資産照合完了" and float(x["time"])>=start)
    logs=[x for x in logs if start<=float(x["time"])<=end]
    part=[x for x in logs if "step" in x]
    def data(samples):
        def stat(k,calc):
            return round(calc(float(x[k]) for x in samples if x.get(k)),3)
        return dict(samples=len(samples),cpu=stat("cpu",mean),rss_peak=stat("rss",max),
                    free_min=stat("available",min),commit_min=stat("commit",min),disk_min=stat("disk",min),
                    pages_in_mean=stat("pages_in",mean),page_reads_mean=stat("page_reads",mean),
                    page_use_max=stat("page_use",max))
    times=[read(RESULT/r/"done.json") for r in RUNS]
    training=sum(r["train_s"] for r in times)
    return dict(start=datetime.fromtimestamp(start,JST).isoformat(),end=datetime.fromtimestamp(float(logs[-1]["time"]),JST).isoformat(),
                elapsed_wall=end-start,elapsed_active=stop,train_s=training,steps_s=TOTAL/training,training=data(part),all=data(logs))


def main():
    p=Progress(formal=True)
    p.high_water=TOTAL
    p.data.update(total=TOTAL,states=dict.fromkeys(RUNS,"完了"))
    p.stage(0,3,"補足検査","未完了試合を含む全学習手数の検算",len(ALL))
    rows=[]
    for i,run in enumerate(ALL,1):
        rows.append(training_rows(run))
        p.tick(i)
    table("training",rows,RESULT)
    p.stage(1,3,"補足集計","残機減少時点・成績差と実測時間",len(ALL))
    ds=read(RESULT/"scores.json")
    scores={(r["run"],r["role"],r["dataset"]):r for r in ds}
    diffs=[]
    loss=[]
    for i,run in enumerate(ALL,1):
        games=read(RESULT/run/"games.json")
        for tag,step in (("Best",read(RESULT/run/"selection.json")["best"]),("Final",LIMIT)):
            def pair(metric,ds):
                return scores[run,tag,ds][metric]-scores["R0-"+run[-2:],tag,ds][metric]
            diffs.append(dict(run=run,role=tag,step=step,score=pair("score","independentL"),
                              splus=pair("clear1","plus")/1000,kills=pair("kills","independentL"),
                              seconds=pair("seconds","independentL")))
            for source in ("plus","independent"):
                group=[g for g in games if g["step"]==step and g["dataset"]==source and
                       (source=="plus" or g["kind"]=="L")]
                for j in range(3):
                    sub=[g for g in group if len(g["losses"])>j]
                    loss.append(dict(run=run,role=tag,dataset=source,order=j+1,games=len(group),n=len(sub),
                              seconds=mean(g["loss_frames"][j][0]/60 for g in sub) if sub else None,
                              kills=mean(g["losses"][j][3] for g in sub) if sub else None,
                              all_three=sum(sum(x[2] for x in g["losses"])==3 for g in group)))
        p.tick(i)
    table("by_loss",loss,RESULT)
    table("by_seed",diffs,RESULT)
    p.stage(2,3,"終盤","残り6体からの全フレーム検算",1)
    f=frames()
    data=resources()
    save(RESULT/"timings.json",data)
    print(rows,f,data,flush=True)
    p.tick(1)
    p.write(force=True,state="完了",task="全学習・評価・第2面追跡・監査完了",remaining=0,eta=0)


if __name__=="__main__":
    main()
