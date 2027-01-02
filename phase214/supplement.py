"""Post-registration distinctions: stage counter versus a next playable decision."""
from statistics import mean
from agent import game
from phase1.env import CODES
from phase20.common import read,save
from phase20.analysis import table
from phase27.traces import training
from phase28 import WORK as LEGACY
from . import RESULT,WORK,ALL,METHODS,RUNS,LIMIT,condition,folder,digest
from .progress import Progress,TOTAL
from .analysis import ROLES,div


def playable(g):
    e=game(g["seed"],skip=4)
    codes=tuple(map(int,CODES["A2"]))
    empty=False
    for i,a in enumerate(g["actions"],1):
        e.act(codes[a])
        n=int(e.getRAM()[17])
        if empty and n:
            return i<len(g["actions"])
        empty=not n
    return False


def main():
    p=Progress()
    p.data.update(states=dict.fromkeys(RUNS,"完了"),total=TOTAL,cumulative=240000000)
    p.stage(0,2,"到達判定","初回突破後の次の判断機会を照合",len(ALL))
    play=[]
    for i,(run,seed) in enumerate(ALL.items(),1):
        base=WORK if run in RUNS else LEGACY
        path=folder(run)
        source=training({path.name:seed},base,path.parent)
        part=[g for g in source if g["clears"]]
        assert all(g["stage"]<3 for g in part)
        play.append(dict(run=run,method=condition(run),role="training",clears=len(part),
            entered=sum(g["stage"]>=2 for g in part),playable=sum(playable(g) for g in part),
            entered3=sum(g["stage"]>=3 for g in part),playable3=0))
        gs=read(RESULT/run/"games.json")
        best=read(RESULT/run/"selection.json")["best"]
        for role,step in (("Final",LIMIT),("Best",best)):
            follow=[g for g in gs if g["step"]==step and g["dataset"]=="follow"]
            def next_decision(s):
                return sum(any(stage==s and n==36 and (f+3)//4<g["steps"] for f,stage,n in g["stage_events"]) for g in follow)
            play.append(dict(run=run,method=condition(run),role=role,clears=len(follow),
                entered=sum(g["stage"]>=2 for g in follow),playable=next_decision(2),
                entered3=sum(g["stage"]>=3 for g in follow),playable3=next_decision(3)))
        p.tick(i)
    for m in METHODS:
        for role in (*ROLES,"training"):
            sub=[x for x in play if x["method"]==m and x["role"]==role]
            play.append(dict(run="all",method=m,role=role,**{k:sum(x[k] for x in sub)
                for k in ("clears","entered","playable","entered3","playable3")}))
    table("playable",play,RESULT)
    p.stage(1,2,"検算","第2面の最終フレームと寄与量・事象分母",5)
    trace=read(RESULT/"replays/clear2.json")
    e=game(trace["seed"],skip=1)
    f=score=0
    log=[]
    for a in trace["actions"]:
        for _ in range(4):
            score+=int(e.act(trace["codes"][a]))
            f+=1
            if f>=7993:
                r=e.getRAM().tolist()
                log.append(dict(frame=f,score=score,remaining=r[17],bits=r[18:24],lives=e.lives(),
                                marker=r[42],over=e.game_over()))
            if e.game_over():
                break
    assert log[0]["remaining"]==1 and log[1]["remaining"]==0 and log[1]["score"]==1460
    assert f==8133 and log[-1]["remaining"]==36 and log[-1]["over"]
    save(RESULT/"stage3_boundary.json",log)
    p.tick(1)
    changes=read(RESULT/"changes.json")
    summaries=[]
    for m in METHODS:
        for role in ROLES:
            for scope in ("frame","decision"):
                subset=[x for x in changes if x["method"]==m and x["scope"]==scope and x["role"]==role
                    and x["dataset"]=="plus" and x["left"]=="all"]
                for same in (True,False):
                    c=[x for x in subset if x["same"]==same]
                    n=sum(x["events"] for x in c)
                    summaries.append(dict(method=m,role=role,scope=scope,same=same,events=n,
                        total=sum(x["events"] for x in subset),post=sum(x["post"] for x in c),
                        post_hits=sum(x["post_hits"] for x in c),
                        **{k:div(sum(x["events"]*x[k] for x in c),n) for k in
                            "input extra latest hidden v abs_v q q0 q1 q2 q3 q4 q5 switch".split()}))
    table("formation_summary",summaries,RESULT)
    p.tick(2)
    perf=[]
    for run in RUNS:
        r=read(RESULT/run/"done.json")
        perf.append(dict(run=run,**{k:r[k] for k in ("steps","train_s","steps_s","wall_s","updates","episodes","highest")},
                         **r["resources"],first_grad=r["first"]["grad"],first_delta=r["first"]["change"]))
    table("speed",perf,RESULT)
    assert sum(r["updates"] for r in perf)==7485000
    p.tick(3)
    refs=read(RESULT/"representatives.json")
    table("replays",[dict(name=name,**row,sha256=digest(RESULT/"replays"/(name+".json")))
                     for name,row in refs.items() if row],RESULT)
    p.tick(4)
    common=read(RESULT/"common_events.json")
    rows=[]
    for m in METHODS:
        for role in ROLES:
            sub=[x for x in common if x["role"]==role and condition(x["run"])==m and x["same"]]
            rows.append(dict(method=m,role=role,n=len(sub),**{k:mean(r[k] for r in sub)
                        for k in "latest extra hidden q switch".split()}))
    table("common_summary",rows,RESULT)
    p.tick(5)
    p.write(force=True,state="完了",task="到達・操作機会の区別と集約検算完了")


if __name__=="__main__":
    main()
