"""Create an immutable inventory and search evidence of seed usage without expanding seed sets."""
from collections import Counter
from pathlib import Path
import re
import zipfile
import numpy as np
from phase20.common import read,save,resources
from phase27.progress import commit_free
from . import RUNS,ALL,WORK,RESULT,CONFIG,TEST,PILOT,MARKS,digest,folder
from .progress import Progress


def main():
    p=Progress()
    path=WORK/"prior.json"
    if (WORK/"started.json").exists() or (RESULT/"config.json").exists():
        raise FileExistsError("Already frozen")
    start=dict(resources(),commit=commit_free(),estimated_GiB=7)
    if start["disk"]<9 or start["commit"]<4096:
        raise InterruptedError("Insufficient initial reserve")
    roots="research outputs results flight training trial config models".split()
    files=[f for d in roots for f in Path(d).rglob("*") if f.is_file() and
           not set(f.parts)&{"phase215",".venv",".tools","__pycache__"} and
           f.suffix not in (".lock",".tmp") and f.name!="progress.json"]
    files+=list(Path(".").glob("*.bat"))+list(Path(".").glob("*.mp4"))
    files+=[Path(n) for n in ("phase1/video.py","phase29/preview.py","legacy_watch.py","watch.py","agent.py","imitate.py")]
    code=[Path(f) for f in read(WORK/"source_before.json") if f.endswith(".py")]
    if not path.exists():
        ledger={}
        p.stage(0,3,"旧資産","学習・評価・動画・起動機能のSHA-256台帳",len(files))
        for i,f in enumerate(files,1):
            ledger[str(f)]=digest(f)
            p.tick(i)
        save(path,ledger)
    ledger=read(path)
    # All trial blocks are bounded at runtime, including a lane's next reset.
    blocks=[(s,s+99999) for s in sorted(set(RUNS.values())|{PILOT,TEST})]+[
        tuple(v) for v in CONFIG["independent"].values()]+[tuple(CONFIG["plus"])]
    hits=Counter()
    contexts={}
    counts=Counter()
    pattern=re.compile(rb"(?<![.a-fA-F0-9])(?:1[456]0\d{5}|18[46]\d{5}|55[12]000\d\d|55300\d{3})(?![a-fA-F0-9.])")
    def scan(stream,name):
        carry=b""
        while chunk:=stream.read(1024*1024):
            data=carry+chunk
            for m in pattern.finditer(data):
                value=int(m[0])
                before=data[max(0,m.start()-45):m.start()]
                after=data[m.end():m.end()+28]
                key=str(name)
                if key.endswith(".csv"):
                    continue
                hits[key]+=1
                example=(before+m[0]+after).decode("utf8","replace")
                if len(contexts.get(key,[]))<3 or re.search(rb"seed.{0,10}$",before,re.I):
                    contexts.setdefault(key,[]).append(example)
            carry=data[-90:]
    p.stage(1,3,"seed","使用履歴・旧実験・予備測定・圧縮データを照合",len(files+code))
    import csv
    for i,f in enumerate(files+code,1):
        if f.suffix in (".json",".jsonl",".txt",".md",".log",".py",".bat"):
            counts["text"]+=1
            with f.open("rb") as data:
                scan(data,f)
        elif f.suffix==".csv":
            counts["csv"]+=1
            with f.open(encoding="utf-8-sig",errors="replace",newline="") as data:
                rd=csv.reader(data)
                header=next(rd,[])
                indices=[j for j,k in enumerate(header) if "seed" in k.lower()]
                if indices:
                    for r in rd:
                        for j in indices:
                            if j<len(r) and pattern.fullmatch(r[j].encode()):
                                hits[str(f)]+=1
                                contexts[str(f)]=[r[j]]
        elif f.suffix==".zip":
            with zipfile.ZipFile(f) as z:
                for name in z.namelist():
                    counts["zip_entries"]+=1
                    with z.open(name) as data:
                        scan(data,str(f)+"/"+name)
        elif f.suffix==".npz":
            counts["npz"]+=1
            with np.load(f,allow_pickle=False) as z:
                for k in z.files:
                    if "seed" in k.lower():
                        counts["seed_arrays"]+=1
                        v=z[k].ravel()
                        if any(np.any((v>=a)&(v<=b)) for a,b in blocks):
                            hits[str(f)]+=1
                            contexts[str(f)]=[k]
        if f.suffix==".pt":
            counts["pt"]+=1
        p.tick(i)
    save(WORK/"contexts.json",contexts)
    old=[]
    eps=list(Path("research").glob("phase*/**/episodes.json"))
    p.stage(2,3,"lane","エピソードの実測seedと次の自動リセットを確認",len(eps))
    for i,f in enumerate(eps,1):
        rows=read(f)
        if rows and "seed" in rows[0]:
            a=min(r["seed"] for r in rows)
            b=max(r["seed"] for r in rows)+16
            old.append(dict(file=str(f),first=a,through_next_lane=b))
            if any(a<=end and b>=start for start,end in blocks):
                raise ValueError(str(f))
        p.tick(i)
    for r in ALL:
        if r not in RUNS:
            assert all((folder(r)/f"{s:07d}.npz").exists() for s in MARKS)
    record=dict(initial=start,ledger_sha256=digest(path),protected=len(ledger),files=counts,
                previous_ranges=old,candidate_blocks=blocks,literal_matches=hits)
    save(WORK/"scan.json",record)
    print(start,len(ledger),counts,len(old),len(hits),hits.most_common(12),flush=True)
    p.write(force=True,state="完了",task="使用履歴・旧資産照合完了")


if __name__=="__main__":
    main()
