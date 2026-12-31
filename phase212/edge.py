"""Offline edge analysis. The requested action is distinct from ALE's actual displacement."""
from collections import defaultdict,Counter
from statistics import mean
import numpy as np
from phase20.common import read,save
from phase20.analysis import table
from phase28.diagnostics import Observer
from phase24.shots import diagnose
from . import RESULT,WORK,ALL,LIMIT,folder


def runs(mask):
    change=np.diff(np.r_[0,mask,0])
    return np.flatnonzero(change==1),np.flatnonzero(change==-1)


class Edge(Observer):
    def __init__(self):
        super().__init__()
        self.frames=[]

    def on_frame(self,frame,action,prev,r):
        self.frames.append((prev[28],r[28],prev[17],r[17]))

    def tabulate(self,g,diag,shots):
        x,y,left,after=np.asarray(self.frames,dtype=np.int16).T
        n=len(x)
        q=np.asarray(self.q,float)
        cmd=np.fromiter(map(int,g["moves"]),np.int8)
        assert len(q)==len(x[::4]) and np.array_equal(q.argmax(1),cmd)
        assert np.array_equal(x[::4],[s[1] for s in self.states])
        stages=1+np.cumsum((left==0)&(after>0))
        phase=np.where(left>=19,1,np.where(left>=7,2,np.where(left>=1,3,0)))
        spans=np.flatnonzero(np.r_[True,(np.diff(stages)!=0)|(np.diff(phase)!=0),True])
        launch=np.zeros(n,bool)
        hit=launch.copy()
        harm=launch.copy()
        locked=launch.copy()
        for s in shots:
            i=s["frame"]-1
            launch[i]=True
            hit[i]=s["result"]=="hit"
        for loss in self.losses:
            if loss["nearby"]:
                i=loss["frame"]-129
                harm[i]=True
                locked[i:loss["frame"]]=True
        edge=(x==35)|(x==117)
        ql=np.maximum(q[:,2],q[:,4])
        qr=np.maximum(q[:,3],q[:,5])
        qs=np.maximum(q[:,0],q[:,1])
        lf=x[::4]==35
        rt=x[::4]==117
        go_l=(cmd==2)|(cmd==4)
        go_r=(cmd==3)|(cmd==5)
        fire=(cmd==1)|(cmd>=4)
        outward=(lf&go_l)|(rt&go_r)
        inward=(lf&go_r)|(rt&go_l)
        gap=np.where(lf,ql-qr,qr-ql)
        # Only count an outward instruction if the decision started on that edge.
        out=np.repeat(outward,4)[:n] & (np.repeat(x[::4],4)[:n]==x)
        full_a,full_b=runs(out)
        dwell_a,dwell_b=runs(edge)
        obs_stop=np.minimum(np.arange(3,n+3,4),n-1)
        stayed=y[obs_stop]==x[::4]
        rows=[]
        for a,b in zip(spans,spans[1:]):
            stage=int(stages[a])
            group=int(phase[a])
            sl=slice(a,b)
            ds=slice((a+3)//4,(b+3)//4)
            ed=edge[sl]
            at=edge[::4][ds]
            active=at&~locked[::4][ds]
            fo=outward[ds]
            i,j=runs(out[sl])
            ia,ib=runs(ed)
            # Entry to first change off that boundary. A segment end can censor an exit.
            ia,ib=ia+a,ib+a
            complete=(y[ib-1]!=x[ib-1])
            fresh=(ia==0)|(~edge[np.maximum(ia-1,0)])
            times=(ib-ia)[complete&fresh]
            entry=bool(ed[0])
            s=dict(stage=stage,band=group,cleared=int(g["clears"]>=stage),
                   frames=int(b-a),kill_band=int(group!=0 and after[b-1]==(18,6,0)[group-1]),decisions=len(at),
                   left=int(lf[ds].sum()),right=int(rt[ds].sum()),edge=int(at.sum()),
                   left_out=int((fo&lf[ds]).sum()),right_out=int((fo&rt[ds]).sum()),
                   outward=int(fo.sum()),inward=int(inward[ds].sum()),
                   outward_fire=int((fo&fire[ds]).sum()),fire=int((at&fire[ds]).sum()),
                   out_stationary=int((fo&stayed[ds]).sum()),
                   stop_stationary=int((at&(cmd[ds]<=1)&stayed[ds]).sum()),stop=int((at&(cmd[ds]<=1)).sum()),
                   unlocked=int(active.sum()),unlocked_out=int((active&fo).sum()),
                   q_left=float(ql[ds][at].sum()),q_right=float(qr[ds][at].sum()),q_stop=float(qs[ds][at].sum()),
                   q_gap=float(gap[ds][at].sum()),ql_gap=float(gap[ds][lf[ds]].sum()),qr_gap=float(gap[ds][rt[ds]].sum()),
                   edge_frames=int(ed.sum()),static=int((ed&(x[sl]==y[sl])).sum()),
                   launches=int((ed&launch[sl]).sum()),hits=int((ed&hit[sl]).sum()),
                   kills=int((ed&(after[sl]<left[sl])).sum()),hit_candidates=int((ed&harm[sl]).sum()),
                   all_shots=int(launch[sl].sum()),all_hits=int(hit[sl].sum()),
                   ground=int(b==n and ed[-1] and diag["ground"]),visited=int(ed.any()),
                   harmed=int((ed&harm[sl]).any()),out_frames=int((j-i).sum()),streaks=len(i),
                   max_out=int((j-i).max(initial=0)),exit_frames=int(times.sum()),exits=len(times),
                   censored=int((fresh&~complete).sum()),inside_start=int(entry),episodes=1)
            rows.append(s)
        assert sum(r["left"] for r in rows)==g["left"] and sum(r["right"] for r in rows)==g["right"]
        assert sum(r["decisions"] for r in rows)==g["steps"]
        return dict(parts=rows,max_out=int((full_b-full_a).max(initial=0)),max_dwell=int((dwell_b-dwell_a).max(initial=0)))


def inspect(g,full=True):
    obs=Edge()
    d,shots=diagnose((g["run"],g["dataset"],g,g["moves"],folder(g["run"])),obs)
    edge=obs.tabulate(g,d,shots)
    if not full:
        return edge
    d["bins"]=[]
    for lo,hi in ((0,36),(19,36),(7,18),(1,6)):
        sub=[x for x in shots if lo<=x["remaining"]<=hi]
        hits=[x["delay"] for x in sub if x["result"]=="hit"]
        d["bins"].append(dict(lo=lo,hi=hi,launches=len(sub),hits=len(hits),frames=sum(hits),
                              wall=sum(x["result"]=="wall" for x in sub),miss=sum(x["result"]=="miss" for x in sub)))
    return dict(d,**obs.summary(g)),edge


def plus_edge(g):
    return inspect(g,False)


def rates(c):
    def div(a,b):
        return c[a]/c[b] if c[b] else None
    n=c["episodes"]
    done=c["kill_band"]
    return dict(segments=n,progressed=done,seconds=c["frames"]/60/n,
        finished_s=c["finished"]/60/done if done else None,
        unfinished_s=(c["frames"]-c["finished"])/60/(n-done) if n>done else None,
        left_rate=div("left","decisions"),right_rate=div("right","decisions"),
        outward_left=div("left_out","left"),outward_right=div("right_out","right"),
        outward_rate=div("outward","edge"),inward_rate=div("inward","edge"),
        fire_out=div("outward_fire","outward"),out_still=div("out_stationary","outward"),
        stop_still=div("stop_stationary","stop"),unlocked_out_rate=div("unlocked_out","unlocked"),
        out_mean_s=c["out_frames"]/60/c["streaks"] if c["streaks"] else None,
        out_max_s=c["longest"]/60,exit_mean_s=c["exit_frames"]/60/c["exits"] if c["exits"] else None,
        edge_accuracy=div("hits","launches"),accuracy=div("all_hits","all_shots"),
        hit_rate=div("harmed","visited"),ground_rate=div("ground","visited"),
        q_left_avg=div("q_left","edge"),q_right_avg=div("q_right","edge"),q_stop_avg=div("q_stop","edge"),
        outward_gap=div("q_gap","edge"),gap_left=div("ql_gap","left"),gap_right=div("qr_gap","right"))


def aggregate(p=None,units=None):
    groups=defaultdict(Counter)
    peaks={}
    if p:
        p.stage(units-3,units,"画面端","画面端・行動価値・区間時間の集計",len(ALL))
    for i,r in enumerate(ALL):
        best=read(RESULT/r/"selection.json")["best"]
        for name,fn in (("games","edge"),("plus","plus_edge")):
            games=read(RESULT/r/(name+".json"))
            records=read(WORK/r/(fn+".json"))
            for g,rec in zip(games,records,strict=True):
                ds,k=g.get("dataset","plus"),g.get("kind","S")
                step=g["step"]
                code=r[3:5]
                if k!="V" and (code not in peaks or rec["max_dwell"]>peaks[code]["max_dwell"]):
                    peaks[code]=dict(run=r,dataset=ds,kind=k,step=step,seed=g["seed"],
                        max_dwell=rec["max_dwell"],max_out=rec["max_out"],sha256=g["actions_sha256"])
                roles=[str(step)] if ds!="plus" else []
                if step==LIMIT:
                    roles.append("Final")
                if step==best:
                    roles.append("Best")
                for part in rec["parts"]:
                    values={a:v for a,v in part.items() if a not in ("stage","band","cleared","max_out")}
                    values["finished"]=part["frames"]*part["kill_band"]
                    for role in roles:
                        for outcome in ("all",str(part["cleared"])):
                            c=groups[ds,k,role,code,part["stage"],part["band"],outcome]
                            c.update(values)
                            c["longest"]=max(c["longest"],part["max_out"])
        if p:
            p.tick(i+1)
    rows=[]
    for (ds,k,role,code,stage,band,success),c in groups.items():
        rows.append(dict(dataset=ds,kind=k,role=role,method=code,stage=stage,band=band,clear=success,**rates(c),**c))
    table("edges",rows,RESULT)
    save(RESULT/"edge_peaks.json",peaks)
    save(RESULT/"edges.json",[x for x in rows if x["role"] in ("Final","Best") and x["kind"]!="V"])
