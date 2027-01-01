"""Last publication check, after the regression suite and without new decisions."""
from pathlib import Path
import re
from xml.etree import ElementTree
from phase20.common import read,save
from phase20.__main__ import exclusive
from . import ALL,CONFIG,RESULT,WORK,RUNS,MARKS,MILLIONS,LIMIT,digest
from .evaluate import evaluation_jobs,VAL
from .progress import Progress,TOTAL


def check():
    p=Progress(formal=True)
    p.high_water=TOTAL
    p.data.update(states=dict.fromkeys(RUNS,"完了"),total=TOTAL)
    p.stage(0,3,"評価範囲","保存した全ゲームseedの集合と件数を再照合",len(ALL))
    counts={}
    assert read(RESULT/"config.json")==CONFIG
    for i,run in enumerate(ALL,1):
        folder=RESULT/run
        best=read(folder/"selection.json")["best"]
        planned=[(run,"validation",step,"V",seed) for step in MARKS for seed in VAL]
        for ds in ("formal","independent","plus"):
            steps=list(dict.fromkeys((LIMIT,best) if ds=="plus" else (*MILLIONS,best)))
            planned.extend(evaluation_jobs(run,ds,steps))
        games=read(folder/"games.json")
        known={(g["step"],g["seed"]):g for g in games if g["dataset"]=="plus" and g["clears"]}
        planned.extend((run,"follow",step,"L",seed) for step,seed in known)
        actual=[(g["run"],g["dataset"],g["step"],g["kind"],g["seed"]) for g in games]
        assert actual==planned and len(actual)==len(set(actual))
        for g in games:
            if g["dataset"]=="follow":
                assert known[g["step"],g["seed"]]["first"]==g["first"]
        counts[run]=len(actual)
        p.tick(i)
    p.stage(1,3,"資料","代表リプレイ・グラフ・リンクの整合性",1)
    paths=list((RESULT/"replays").glob("*.json"))
    for path in paths:
        assert read(path)==read(WORK/"replays"/path.name)
    charts=list(RESULT.glob("*.svg"))
    for path in charts:
        ElementTree.parse(path)
    for path in [Path("phase213/README.md"),*RESULT.glob("*.md")]:
        for url in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf8")):
            assert url.startswith(("https","#")) or (path.parent/url).is_file(),url
    p.tick(1)
    ledger=read(WORK/"prior.json")
    p.stage(2,3,"旧資産","回帰試験後のSHA-256照合",len(ledger))
    for i,(path,h) in enumerate(ledger.items(),1):
        if digest(Path(path))!=h:
            raise ValueError(path)
        p.tick(i)
    report=dict(verified_evaluation_lists=counts,prior_assets=len(ledger),charts=len(charts),
                replays=len(paths),matched_configs=True)
    print(report)
    save(RESULT/"publication_checks.json",report)
    p.write(force=True,state="完了",task="Phase 2.13　正式学習・評価・追跡・最終監査完了",eta=0,remaining=0)


if __name__=="__main__":
    with exclusive(WORK):
        check()
