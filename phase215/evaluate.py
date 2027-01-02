"""CPU greedy inference, immutable validation choices and bounded shards."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from multiprocessing import get_context
from statistics import mean
import numpy as np

from phase1.settings import SEEDS
from phase20.common import atomic,read,save,resources
from phase20.evaluate import (weights,episode,VAL,gamma_of,temporal_of,loss_of,penalty_of,reward_of,check_schedule)
from phase27.progress import commit_free
from phase214.evaluate import preserve
from . import (RESULT,WORK,ALL,RUNS,LIMIT,MARKS,MILLIONS,PLUS,INDEPENDENT,PREVIOUS,
               condition,folder,model,spec,digest,TRACK)

SETS={"validation":("V",VAL,"検証評価"),"S":("S",SEEDS["S"],"正式S"),"L":("L",SEEDS["L"],"正式L"),
      "IS":("S",INDEPENDENT["S"],"独立S"),"IL":("L",INDEPENDENT["L"],"独立L"),
      "plus":("S",PLUS,"S+"),"follow":("L",None,"第2面・第3面追跡")}
LIMITS=(20,100,30,100,100,1000)
STARTS=(20000000,30000000,31000000,55100000,55200000,55300000)
BLOCK=80


def metadata(run,s):
    path=model(run,s)
    home=folder(run)
    cfg=read(home/"config.json")
    m=condition(run)
    if cfg.get("seed")!=ALL[run] or cfg.get("run")!=home.name or s not in MARKS:
        raise ValueError("Seed or path mismatch")
    expected=dict(spec(m),train_seed=ALL[run])
    if run in RUNS or m!="O1":
        with np.load(path,allow_pickle=False) as z:
            if cfg.get("input_spec")!=expected or any(k not in z or z[k].item()!=v for k,v in expected.items()):
                raise ValueError("Input schema mismatch")
    check_schedule(path,"LR1",s)
    net=weights(path)
    if (temporal_of(path),loss_of(path),gamma_of(path),len(net),reward_of(path),penalty_of(path),
        getattr(net,"method","O1"),sum(a.size+b.size for a,b in net))!=(
            (4,3),"L0",.99,5,"R0",0,m,spec(m)["parameters"]):
        raise ValueError(f"Model mismatch {path}")
    return digest(path)


def play(job):
    run,dataset,s,kind,seed,*expected=job
    path=model(run,s)
    if getattr(weights(path),"method","O1")!=condition(run):
        raise ValueError("Unexpected representation")
    lost,clears,points,entered,log=[],[],[],[],bytearray()
    first=None
    playable=1
    reached={}
    def observe(e,a,r,info):
        nonlocal first,playable
        if r:
            points.append([e.steps,int(r)])
        if info["life_lost"]:
            lost.append([e.steps,e.frames,info["life_lost"],e.kills])
        if info["stage_entered"]:
            entered.append([e.frames,e.lives,e.steps,None if e.done else e.steps+1])
            if not e.done:
                playable=e.stage
        if info["stage_clear"]:
            clears.append([e.frames,e.lives,e.steps,e.score])
        if first is None:
            log.append(a+48)
            if e.clears:
                first=[e.steps,e.score,e.lives,e.frames,e.kills,e.stage,sha256(log).hexdigest()]
                if expected and (first!=expected[0] or log.decode()!=expected[1]):
                    raise ValueError("S+ follow-up prefix mismatch")
        if e.kills>=36 and e.kills in TRACK:
            reached.setdefault(str(e.kills),e.frames)
    g=episode((path,s,kind,seed,"R0"),observe)
    if expected and not first:
        raise ValueError("Missing clear")
    assert sum(x[1] for x in points)==g["score"]==g["reward_sum"]
    return dict(g,run=run,dataset=dataset,losses=lost,points=points,first=first,cleared_at=clears,
                entered=entered,playable=playable,reached=reached,frames=round(g["seconds"]*60),
                actions_sha256=sha256(g["moves"].encode()).hexdigest())


def roles(best):
    return {**{f"{s//1000000}M":s for s in MILLIONS[:-1]},"Final":LIMIT,"Best":best}


def jobs(run,name,best=None):
    if name=="follow":
        return [(run,name,g["step"],"L",g["seed"],g["first"],g["moves"]) for g in games(run,"plus") if g["clears"]]
    kind,seeds,_=SETS[name]
    i=list(SETS).index(name)
    if run not in ALL or seeds!=range(STARTS[i],STARTS[i]+LIMITS[i]):
        raise ValueError("Unexpected seed range")
    marks=MARKS if i==0 else sorted(set([LIMIT,best] if name=="plus" else [*MILLIONS,best]))
    if len(marks)>(53 if not i else 2 if i==5 else 6) or not set(marks)<=set(MARKS):
        raise ValueError("Unexpected models")
    return [(run,name,s,kind,t) for s in marks for t in seeds]


def write_block(path,rows):
    def write(f):
        with gzip.GzipFile(filename="",fileobj=f,mode="wb",compresslevel=3,mtime=0) as out:
            for r in rows:
                out.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n")
    atomic(path,write)


def stream(path):
    with gzip.open(path,"rb") as source:
        for line in source:
            yield json.loads(line)


def blocks(run,key):
    home=WORK/run/key
    index=read(home/"index.json")
    if not index:
        raise FileNotFoundError(home)
    for name,signature in index["blocks"].items():
        path=home/name
        if digest(path)!=signature:
            raise ValueError(path)
        yield path


def games(run,*names):
    for key in names or SETS:
        for path in blocks(run,key):
            yield from stream(path)


class Pool:
    """Lower the ceiling only between bounded jobs; no experiment state in workers."""
    def __init__(self,n=5):
        self.pool=None
        self.cap=n
        self.n=0

    def __enter__(self):
        return self

    def __exit__(self,*args):
        if self.pool:
            self.pool.terminate()
            self.pool.join()
            self.pool=None

    def batch(self,p,fn,items,offset):
        sample=resources()
        mb=sample["available"]
        free=commit_free()
        if self.n and (mb<950 or free<4650):
            self.cap=max(1,self.n-1)
        if not self.n:
            self.cap=min(self.cap,max(1,int((mb-600)/190)),max(1,int((free-4100)/260)))
        if self.cap!=self.n:
            self.__exit__()
            self.n=self.cap
            self.pool=get_context("spawn").Pool(self.n)
        p.data["workers"]=self.n
        rows=[]
        for i,row in enumerate(self.pool.imap(fn,items,chunksize=2),1):
            rows.append(row)
            if i%20==0 and "counts" in row:
                avg=lambda k:mean(g[k] for g in rows)
                p.data.update(mean_score=avg("score"),kills=avg("kills"),high=max(g["score"] for g in rows),
                    stage=max(g["stage"] for g in rows),playable=max(g["playable"] for g in rows),
                    survival=avg("seconds"),max_kills=max(g["kills"] for g in rows))
            p.tick(offset+i)
        return rows


def execute(p,pool,run,key,tasks,fn=play,review=False,renew=False):
    home=WORK/run/key
    marker=home/"index.json"
    previous=read(marker)
    if not previous and review:
        raise ValueError(marker)
    manifest={}
    for i in range(0,len(tasks),BLOCK):
        unit=tasks[i:i+BLOCK]
        path=home/f"{i:05d}.jsonl.gz"
        check=home/(path.name+(".checked" if review else ".saved"))
        stamp=sha256(repr(unit).encode()).hexdigest()
        known=read(check)
        if not renew and known and known==[stamp,digest(path)]:
            p.tick(i+len(unit))
        else:
            rows=pool.batch(p,fn,unit,i)
            if review or previous or path.exists():
                for j,(a,b) in enumerate(zip(stream(path),rows,strict=True)):
                    if a!=b:
                        raise RuntimeError((path,i+j,[k for k in a if a[k]!=b.get(k)]))
            else:
                write_block(path,rows)
            save(check,[stamp,digest(path)])
        manifest[path.name]=digest(path)
    preserve(marker,dict(count=len(tasks),blocks=manifest),review)
    if not tasks:
        p.tick(1)
    return len(tasks)


def validate(p,pool):
    best={}
    for i,r in enumerate(ALL):
        queue=jobs(r,"validation")
        p.stage(i,len(ALL),r,"検証評価・全53時点",len(queue),"validation")
        hashes={str(s):metadata(r,s) for s in MARKS}
        execute(p,pool,r,"validation",queue)
        scores=Counter()
        for g in games(r,"validation"):
            scores[g["step"]]+=g["score"]
        best[r]=max(MARKS,key=scores.get)
        selection=dict(best=best[r],sha256=hashes)
        if r not in RUNS and selection!=read(PREVIOUS/r/"selection.json"):
            raise ValueError(r)
        preserve(RESULT/r/"selection.json",selection,False)
    preserve(RESULT/"best.json",best,False)
    return best


def evaluate(p,review=False,renew=False):
    with Pool(4 if review else 5) as pool:
        best=read(RESULT/"best.json") if review else validate(p,pool)
        groups=list(SETS) if review else list(SETS)[1:]
        count=Counter()
        for i,run in enumerate(ALL):
            if not review:
                count["validation"]+=1060
            for j,key in enumerate(groups):
                queue=jobs(run,key,best[run])
                p.stage(i*len(groups)+j,len(ALL)*len(groups),run,
                    ("再評価・全列照合 " if review else "")+SETS[key][2],len(queue),
                    "verification" if review else "evaluation")
                count[key]+=execute(p,pool,run,key,queue,review=review,renew=renew)
            if not review:
                dest=RESULT/run/"games.jsonl.gz"
                def slim():
                    for g in games(run):
                        for k in ("moves","points"):
                            del g[k]
                        yield g
                if not dest.exists():
                    write_block(dest,slim())
                if not all(a==b for a,b in zip(slim(),stream(dest),strict=True)):
                    raise ValueError(dest)
    n=sum(count.values())-count["follow"]
    assert 60480==len(ALL)*(53*20+6*330+2*1000)
    if not review:
        preserve(RESULT/"counts.json",dict(logical=60480,distinct=n,saved=60480-n,counts=count,
                 follow=count["follow"]),False)
    if review:
        assert read(RESULT/"counts.json")["counts"]==count
        save(RESULT/"rechecked.json",dict(total=sum(count.values()),counts=count,full_actions=True))
    print(count,flush=True)
