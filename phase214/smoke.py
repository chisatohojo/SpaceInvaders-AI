"""Short, disposable input-path benchmarks and play/diagnostic round trips."""
from tempfile import TemporaryDirectory
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
from phase20.train import snapshot
from phase20.evaluate import save_trace
from phase20.common import save
from phase29.playback import Playback
from phase1.episodes import replay
from . import WORK,RESULT,RUNS,condition
from .features import packed
from .learner import Learner
from .evaluate import play,frames
from .probe import FIXED
from .progress import Progress
from .__main__ import match


def storage(method):
    rng=np.random.default_rng(214)
    # This microbenchmark isolates the memory/gather tradeoff. It is not a training run.
    raw=rng.integers(0,256,(100000,512),dtype=np.uint8)
    raw.reshape(-1,128)[:,26]=40
    before=time.perf_counter()
    extended=packed(raw,method)
    pack_s=time.perf_counter()-before
    idx=rng.integers(0,len(raw),(4000,32))
    start=time.perf_counter()
    for j in idx:
        live=packed(raw[j],method)
    live_s=time.perf_counter()-start
    start=time.perf_counter()
    for j in idx:
        cached=extended[j]
    cached_s=time.perf_counter()-start
    assert np.array_equal(live,cached)
    return dict(raw_pair_bytes=raw.nbytes*2,cached_pair_bytes=extended.nbytes*2,
        expand_100k_s=pack_s,draw_expand_us=live_s*250,draw_cached_us=cached_s*250)


def main():
    if (WORK/"started.json").exists():
        raise FileExistsError("Pre-training only")
    p=Progress()
    p.stage(0,1,"入力経路","モデル照合・再生・バッファ速度",13)
    result={}
    for i,(run,seed) in enumerate(RUNS.items(),1):
        method=condition(run)
        with TemporaryDirectory(dir=WORK) as tmp:
            root=Path(tmp)
            a=Learner(seed,16,experiment=method)
            path=root/run/"0000000.npz"
            snapshot(a,path)
            save(path.parent/"config.json",dict(a.config,seed=seed,run=run))
            match(run,root,[0])
            if method not in result:
                result[method]=storage(method)
            with patch("phase214.evaluate.model",return_value=path),patch("phase214.evaluate.folder",return_value=path.parent):
                for ds in ("pilot","ablation"):
                    g=play((run,ds,0,"L",18100014))
                    x=frames(g)
                    assert x["mc_error"]<1e-8
                    if ds=="pilot":
                        save_trace(root/"test.json",g,run,path)
                        assert replay(root/"test.json")["score"]==g["score"]
            del a
        p.tick(i)
    for i,path in enumerate(FIXED,7):
        t=Playback(path)
        assert t.layers and len(t.layers[0]["x"])==512
        p.tick(i)
    save(RESULT/"storage.json",dict(trials=result,matched_initials=list(RUNS),round_trips=6,
        ablation_return_checks=6,legacy_playbacks=7))
    p.write(force=True,state="完了",task="入力経路の検証完了")


if __name__=="__main__":
    main()
