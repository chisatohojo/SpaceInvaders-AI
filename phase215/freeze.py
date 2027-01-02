import re
import zipfile
from pathlib import Path
from phase20.common import read,save
from . import WORK,RESULT,CONFIG
from .progress import Progress


def main():
    p=Progress()
    data=read(WORK/"scan.json")
    paths=[Path(x) for x in read(WORK/"prior.json") if x.endswith(".pt")]
    p.stage(0,1,"seed","完全チェックポイントの進行中laneを検査",len(paths))
    active={}
    for i,path in enumerate(paths,1):
        with zipfile.ZipFile(path) as z:
            with z.open(next(k for k in z.namelist() if k.endswith("data.pkl"))) as f:
                buf=b""
                while chunk:=f.read(1048576):
                    buf=buf[-256:]+chunk
                    for m in re.finditer(rb"seeds.{0,16}?\(((?:J.{4})+)e",buf,re.S):
                        v=[int.from_bytes(m[1][j+1:j+5],"little") for j in range(0,len(m[1]),5)]
                        if any(a<=x<=b for x in v for a,b in data["candidate_blocks"]):
                            raise ValueError(path)
                        active[path.as_posix()]=v
        p.tick(i)
    print("active",len(active),"other", [str(x) for x in paths if x.as_posix() not in active])
    save(WORK/"active.json",active)
    if len(active)!=data["files"]["pt"]:
        raise ValueError("Some checkpoint lanes could not be verified")
    p.write(force=True,state="完了",task="進行中lane照合完了")


def freeze_after_review(matches):
    """Require the caller to acknowledge exactly the manually reviewed non-seed contexts."""
    data=read(WORK/"scan.json")
    if matches!=read(WORK/"contexts.json") or set(matches)!=set(data["literal_matches"]):
        raise ValueError("Review candidate overlaps first")
    if (WORK/"started.json").exists() or (RESULT/"config.json").exists():
        raise FileExistsError("Already frozen")
    data.update(active_lanes=read(WORK/"active.json"),conflicts=[],formula="base + lane + 16*reset",
                reviewed_non_seed_matches=True)
    if len(data["active_lanes"])!=data["files"]["pt"]:
        raise ValueError("Missing lane audit")
    save(RESULT/"seeds.json",data)
    save(RESULT/"config.json",CONFIG)


if __name__=="__main__":
    main()
