from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import subprocess
import unittest
import numpy as np
import torch
from phase20.common import read,save
from phase20.train import load_checkpoint
from phase20.evaluate import weights
from phase29.playback import Playback
from phase214.features import encode
from phase215 import condition,TEST,RESULT,ALL,MARKS,PREVIOUS,model
from phase215.progress import Progress
from phase215.learner import Learner
from phase215.evaluate import jobs,play,metadata,SETS
from phase215.training import learn,compare_initial
from phase215.counter import branches


class SeedTests(unittest.TestCase):
    def test_jobs(self):
        self.assertEqual(sum(len(jobs(r,k,1200000+100000)) for r in ALL for k in SETS if k!="follow"),60480)
        self.assertEqual(len(jobs("O1-S6","plus",5000000)),1000)
        with self.assertRaises(ValueError):
            jobs("O1-S6","plus",123)
        self.assertEqual(len(ALL),12)
        self.assertNotEqual(model("O1-S6",0).parent,model("O1-S1",0).parent)
        for run in ["O1-S1","O4-X-S1"]:
            for s in MARKS:
                self.assertEqual(metadata(run,s),read(PREVIOUS/run/"selection.json")["sha256"][str(s)])

    def test_follow(self):
        job=("O4-X-S2","plus",4800000,"S",54300533)
        a=play(job)
        self.assertEqual(a,play(job))
        job=("O4-X-S2","follow",4800000,"L",54300533,a["first"],a["moves"])
        g=play(job)
        self.assertEqual((g["stage"],g["playable"],g["kills"],g["frames"]),(3,2,72,8133))
        with self.assertRaises(ValueError):
            play((*job[:-1],"5"+a["moves"]))

    def test_branches(self):
        from phase215.viewer import paint
        from phase29.render import Canvas
        from phase1.episodes import replay
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            rows=branches(None,home=d)
            self.assertEqual([r["kills"] for r in rows],[72,80,80,80,72,80,72])
            paths=[d/"counterfactual"/n for n in ("original.json","action0_noop.json")]
            with self.assertRaises(ValueError):
                replay(paths[1])
            with self.assertRaises(ValueError):
                Playback(paths[1])
            pair=[(Playback(f,comparison=True),read(f)) for f in paths]
            paint(Canvas(),pair,8450,True,.5)
            self.assertEqual([a.frame for a,_ in pair],[8133,8450])
            from phase215.viewer import event_frames
            self.assertEqual(event_frames(pair[0][0])["transfer_hit"][-1],8005)

    def test_monitor(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=Progress(work=root,formal=True)
            p.stage(2,10,"O1-S4","test",5,"evaluation")
            p.tick(4)
            for i in range(2):
                shot=root/f"test{i}.png"
                subprocess.run([sys.executable,"-m","phase20.monitor","--status",str(p.status),
                                "--shot",str(shot),"--seconds","0.15"],check=True,timeout=15)
                self.assertGreater(shot.stat().st_size,2000)
            self.assertLess(p.data["overall"],1)
            self.assertEqual(p.data["width"],512)

    def test_resume(self):
        self.match_initial= {}
        for m in ("O1","O4-X"):
            self.restart(m+"-S0")
        compare_initial(*self.match_initial.values())

    def restart(self,run):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            def trial(root,n,resume=False):
                root.mkdir(exist_ok=True)
                p=Progress(work=root)
                learn(run,TEST,p,0,root,root,n,resume)
                a=Learner(TEST,16,experiment=condition(run))
                m=load_checkpoint(a,root/(run+".pt"))
                return a,m
            trial(base/"a",10080)
            with self.assertRaises(ValueError):
                load_checkpoint(Learner(TEST,16,experiment="O1" if run.startswith("O4") else "O4-X"),base/"a"/(run+".pt"))
            with self.assertRaises(ValueError):
                load_checkpoint(Learner(TEST+1,16,experiment=condition(run)),base/"a"/(run+".pt"))
            a,m=trial(base/"a",12000,True)
            self.match_initial[run]=a.initial
            view=Playback(base/"a"/run/"0010000.npz",TEST)
            self.assertEqual(view.observation,condition(run))
            b,n=trial(base/"b",12000)
            self.assertEqual((a.actions,a.first,a.updates),(b.actions,b.first,b.updates))
            self.assertEqual(m["games"],n["games"])
            self.assertEqual(m["prefixes"],n["prefixes"])
            for x,y in [(a.history,b.history),(encode(a.history,a.method),encode(b.history,b.method)),(m["obs"],n["obs"]),*zip(a.buffer.data,b.buffer.data)]:
                np.testing.assert_array_equal(x,y)
            for q,w in zip(a.pending.queues,b.pending.queues,strict=True):
                for x,y in zip(q,w,strict=True):
                    np.testing.assert_array_equal(x[0],y[0])
                    self.assertEqual(x[1:],y[1:])
            for x,y in [(a.online,b.online),(a.target,b.target)]:
                for v,w in zip(x.parameters(),y.parameters(),strict=True):
                    self.assertTrue(torch.equal(v,w))
            for x,y in zip(a.optimizer.state.values(),b.optimizer.state.values(),strict=True):
                for k in x:
                    self.assertTrue(torch.equal(x[k],y[k]))
            self.assertEqual(a.rng.bit_generator.state,b.rng.bit_generator.state)
            np.testing.assert_array_equal(a.rng.integers(a.buffer.total,size=320),b.rng.integers(b.buffer.total,size=320))
            for x,y in zip(a.buffer.batch(a.rng),b.buffer.batch(b.rng),strict=True):
                self.assertTrue(torch.equal(x,y))
