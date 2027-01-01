"""Inventory before any training. Check text records, zipped replay logs and seed-bearing arrays."""
from pathlib import Path
from collections import Counter
import re
import zipfile
import numpy as np
from phase20.common import save,read
from . import WORK,RESULT,CONFIG,digest
from .progress import Progress


def main():
    WORK.mkdir(exist_ok=True,parents=True)
    if (RESULT/"config.json").exists() or any((WORK/n).exists() for n in ("prior.json","started.json")):
        raise FileExistsError("Baseline already frozen")
    p=Progress()
    from phase20.common import resources
    from phase27.progress import commit_free
    initial=dict(resources(),commit=commit_free(),estimated_GiB=6)
    if initial["disk"]<8 or initial["commit"]<4096:
        raise InterruptedError("Insufficient starting reserve")
    roots="research outputs models results flight training trial config".split()
    files=[f for d in roots for f in Path(d).rglob("*") if f.is_file() and
           not set(f.parts)&{"phase214",".venv",".tools","__pycache__"} and
           f.suffix not in (".lock",".tmp") and f.name!="progress.json"]
    code=[f for d in Path(".").glob("phase*") if d.name!="phase214" for f in d.glob("*.py")]
    p.stage(0,2,"保護","旧研究資産のハッシュ台帳作成",len(files))
    ledger={}
    for i,f in enumerate(files,1):
        ledger[str(f)]=digest(f)
        p.tick(i)
    matches=[]
    counts=Counter()
    pattern=re.compile(rb"(?<![\da-f.])54(?:[12]000\d\d|300\d{3})(?![\da-f])")
    def scan(data,name):
        match=pattern.search(data)
        if match:
            matches.append([str(name),match[0].decode()])
    p.stage(1,2,"事前検査","候補seedと旧設定・圧縮記録の照合",len(files)+len(code))
    for i,f in enumerate(files+code,1):
        if f.suffix in (".json",".jsonl",".csv",".md",".txt",".py",".log"):
            counts["text"]+=1
            scan(f.read_bytes(),f)
        elif f.suffix==".zip":
            with zipfile.ZipFile(f) as z:
                for k in z.namelist():
                    counts["zip_entries"]+=1
                    scan(z.read(k),k)
        elif f.suffix==".npz":
            counts["npz"]+=1
            with np.load(f,allow_pickle=False) as z:
                for k in z.files:
                    if "seed" in k.lower():
                        counts["seed_arrays"]+=1
                        scan(str(z[k].tolist()).encode(),f)
        p.tick(i)
    data=dict(initial=initial,files=len(files),counts=dict(counts),matches=matches,roots=roots,
              independent=CONFIG["independent"],plus=CONFIG["plus"])
    print(data,flush=True)
    save(WORK/"seeds.json",data)
    if matches:
        raise ValueError("Review candidate range")
    save(WORK/"prior.json",ledger)
    save(RESULT/"seeds.json",dict(data,ledger_sha256=digest(WORK/"prior.json")))
    save(RESULT/"config.json",CONFIG)
    p.write(force=True,state="完了",task="保護台帳と独立seedを固定")


if __name__=="__main__":
    main()
