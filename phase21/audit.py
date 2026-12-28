"""Compare an isolated re-evaluation with the first pass, including exact action sequences."""
from argparse import ArgumentParser
from pathlib import Path
from phase1.episodes import digest
from phase20.common import read, save
from . import RUNS, WORK, RESULT


def audit(review,runs=RUNS,work=WORK,root=RESULT):
    results={}
    recorded=read(root/"audit.json",{})
    for run in runs:
        source=root/run
        dest=review/run
        files=["games.json","formal.json","selection.json","curve.json","moves.json"]
        files.extend(p.relative_to(source).as_posix() for p in sorted((source/"replays").glob("*.json")))
        assert len(files)==10
        hashes={}
        for name in files:
            path=(work/run if name=="moves.json" else source)/name
            hashes[name]=digest(dest/name)
            if name=="moves.json" and not path.is_file():
                expected=recorded["runs"][run]["sha256"][name]
            else:
                expected=digest(path)
            assert hashes[name]==expected,(run,name)
        games=read(dest/"games.json")
        steps=sum(r["steps"] for r in games)
        assert steps==sum(map(len,read(dest/"moves.json")))
        results[run]=dict(games=len(games),actions=steps,sha256=hashes)
    out=dict(games=sum(r["games"] for r in results.values()),actions=sum(r["actions"] for r in results.values()),
             matching_files=sum(len(r["sha256"]) for r in results.values()),runs=results)
    save(root/"audit.json",out)
    print(out["games"],out["actions"],out["matching_files"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("review",type=Path,nargs="?",default=None)
    args=parser.parse_args()
    audit(args.review or max(WORK.glob("review-*")))
