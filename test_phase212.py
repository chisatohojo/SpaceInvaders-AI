import tempfile
import unittest
import os
import sys
import subprocess
from pathlib import Path
import torch
import numpy as np
from phase20.train import load_checkpoint
from phase212.__main__ import learn
from phase212.progress import Progress
from phase212.learner import Learner
from phase212.replay import Ring,Stages
from phase212.simulate import fixture,simulate


class AdaptiveTests(unittest.TestCase):
    def test_mock(self):
        self.assertEqual(len(simulate(2000)),29)

    def test_rounding_and_fallback(self):
        for multiplier,stock,allowed in [(2,100,{0,1}),(4,200,{2,3}),(2,500,{3,4}),(4,250,{3,4})]:
            b=fixture(stock,multiplier)
            counts={int((b.draw()<stock).sum()) for _ in range(500)}
            self.assertEqual(counts,allowed)
        b=fixture(1,4,11)
        for _ in range(40):
            self.assertEqual((b.draw()<1).sum(),1)
        self.assertEqual(b.short,40)
        c=fixture(99,2,100)
        self.assertTrue(all(max(c.draw())<100 for _ in range(50)))
        self.assertEqual(c.natural,50)

    def test_partial(self):
        b=Ring(19,2,100)
        x=np.zeros((1,512),np.float32)
        b.later=[False]
        for k in (0,1):
            x[:,17-128]=k/255
            b.append(x,[0],[0],x,[False],[3])
            if not k:
                self.assertTrue((b.draw()==0).all())
            else:
                self.assertTrue((b.draw()<2).all())

    def test_wrap(self):
        b=fixture(8,4,100)
        rng=np.random.default_rng(71)
        for j in range(60):
            x=np.zeros((16,512),np.float32)
            x[:,17]=3/255
            x[:,17-128]=rng.integers(0,37,size=16)/255
            b.later=[True]*16
            b.append(x,[0]*16,[0]*16,x,[False]*16,[1]*16)
            b.validate()
            idx=b.draw()
            self.assertTrue((idx<100).all())
            b.batches-=1

    def test_boundaries(self):
        b=Ring(18,4,100)
        q=Stages(2,3,.99)
        def x(a,c):
            y=np.zeros((2,512),np.float32)
            y[:,17]=1/255
            y[:,17-128]=np.array([a,c])/255
            return y
        for j,(start,end) in enumerate([((7,2),(6,1)),((6,1),(0,0)),((0,36),(36,35)),
                                        ((36,35),(6,1)),((6,1),(5,0))]):
            q.push(b,x(*start),[0,0],[0,0],x(*end),np.array([False,j==1]),np.array([j==4,j==4]))
        b.validate()
        self.assertEqual(b.total,10)
        self.assertEqual(len(q),0)
        self.assertEqual(b.tags[:10].tolist(),[2,1,0,6,0,7,13,0,0,1])
        self.assertEqual(b.data[-1][:10].tolist(),[2,1,3,3,3,2,1,3,2,1])
        self.assertFalse(q.later.any())

    def test_rng(self):
        b=fixture(8,2,100)
        a,c=np.random.default_rng(3),np.random.default_rng(3)
        b.batch(a)
        c.integers(0,100,size=32)
        self.assertEqual(a.bit_generator.state,c.bit_generator.state)

    def test_resume(self):
        from test_phase210 import AlphaTests
        eq=AlphaTests().equal
        with tempfile.TemporaryDirectory() as tmp:
            def run(name,n,resume=False):
                root=Path(tmp)/name
                learn("M1-E4-S2",18009914,Progress(work=root),0,root,root,n,resume)
                return root/"M1-E4-S2.pt"
            x=run("a",12000)
            run("b",11008)
            y=run("b",12000,True)
            a,b=[Learner(18009914,16,replay_id="E4") for _ in range(2)]
            m,n=load_checkpoint(a,x),load_checkpoint(b,y)
            for k in ("games","seeds","prefixes","obs","td"):
                eq(m[k],n[k])
            for k in ("online","target","optimizer","rng","torch_rng","history","actions","samples"):
                eq(a.state()[k],b.state()[k])
            for k in ("tags","position","uses","data","sampled","count","inventory","registered"):
                eq(getattr(a.buffer,k),getattr(b.buffer,k))
            for j,size in enumerate(a.buffer.count):
                eq(a.buffer.index[j,:size],b.buffer.index[j,:size])
            eq(a.buffer.random.bit_generator.state,b.buffer.random.bit_generator.state)
            for _ in range(16):
                a.buffer.batch(a.rng)
                b.buffer.batch(b.rng)
                eq(a.buffer.i,b.buffer.i)
            with self.assertRaises(ValueError):
                load_checkpoint(Learner(18009914,16,replay_id="E3"),x)

    def test_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=Progress(work=root)
            p.write(force=True,total=14000000,step=4000000,cumulative=164000000,stock=.02,observed=.09,
                    late_target=.1,late_count=2000,shortage=.07,lift=4.5,reuse=30,replay_id="E3",max_reuse=52,current_goal=.04,multiplier=2,zero_rate=.25)
            for i in range(2):
                shot=root/f"{i}.png"
                subprocess.run([sys.executable,"-m","phase20.monitor","--status",str(p.status),
                    "--shot",str(shot),"--seconds","0.15"],env=dict(os.environ,SDL_VIDEODRIVER="dummy"),check=True)
                self.assertTrue(shot.exists())


    def test_case_and_jumps(self):
        from phase29.playback import Playback
        from phase211.focus import audit
        with tempfile.TemporaryDirectory() as tmp:
            report=audit(Path(tmp))
        self.assertEqual(report["window"]["frames"],876)
        self.assertNotIn("s2_1",report["marks"])
        t=Playback("research/phase210/replays/matched_P1.json")
        t.seek(t.frames)
        self.assertEqual(t.x,117)
        self.assertGreaterEqual(t.out_frames,176)
        t.seek(1)
        self.assertEqual((t.x,t.action,t.out_frames),(35,4,1))
        t.reset()
        self.assertEqual(t.out_frames,0)
        path=Path("research/phase212/replays/E4_long_edge.json")
        if path.exists():
            p=Playback(path)
            p.seek(1724)
            self.assertEqual((p.x,p.out_frames),(117,812))
            p.seek(1725)
            self.assertEqual((p.x,p.out_frames),(35,0))
            p.seek(1724)
            self.assertEqual((p.x,p.out_frames),(117,812))
        for mark in ("last","s2_3","s2_6","over"):
            t.seek(t.jumps()[mark])
            self.assertEqual(t.stage,2)
            if mark!="over":
                self.assertEqual(t.since,t.frame)

    def test_compat(self):
        from phase212.evaluate import play,read,folder
        from phase212.plus import wilson
        from phase212.strata import details
        from collections import Counter
        for r in ("M1-E0-S1","M1-P1-S1"):
            g=play((r,"validation",0,"V",20000000))
            old=read(folder(r)/"games.json")[0]
            self.assertTrue(all(g[k]==old[k] for k in old if k!="run"))
        self.assertEqual(wilson(0,0),(None,None))
        self.assertAlmostEqual(wilson(0,1000)[1],.003827,places=5)
        h=details(Counter({0:50,2:49,100:1}))
        self.assertEqual(h["p50"],1)
        self.assertEqual(h["p99"],2)
        self.assertAlmostEqual(h["top1_share"],100/198)

    def test_stratum_resume(self):
        import pickle
        b=fixture(8,4,100)
        stream=np.random.default_rng(42)
        for _ in range(5):
            b.batch(stream)
        c=pickle.loads(pickle.dumps(b))
        for _ in range(32):
            b.batch(stream)
            c.batch(stream)
            self.assertTrue(np.array_equal(b.i,c.i))
        for x in (b,c):
            x.flush(100000)
        self.assertEqual(b.blocks,c.blocks)

    def test_multiplier_one(self):
        # Equal marginal probability. Unlike replacement sampling, batch variance differs.
        b=fixture(100,1)
        rng=np.random.default_rng(11000000)
        total=20000
        control=(rng.integers(10000,size=(total,32))<100).sum(axis=1)
        adaptive=np.array([(b.draw()<100).sum() for _ in range(total)])
        self.assertAlmostEqual(control.mean(),adaptive.mean(),delta=.02)
        self.assertAlmostEqual(adaptive.mean(),.32,delta=.015)
        self.assertLess(adaptive.var(),control.var())

    def test_edge_case(self):
        from phase212.evaluate import play,diagnose
        from phase211.evaluate import diagnose as prior
        for job in [("M1-P1-S2","focus",5000000,"L",50200007),
                    ("M1-E2-S1","plus",3200000,"S",30000018)]:
            g=play(job)
            d,e=diagnose(g)
            self.assertEqual(d,prior(g))
            self.assertEqual(sum(x["frames"] for x in e["parts"]),round(g["seconds"]*60))
            self.assertEqual(sum(x["right"] for x in e["parts"]),g["right"])
            if g["kills"]==70:
                self.assertEqual(e["max_out"],432)
                self.assertEqual(e["parts"][-1]["stage"],2)
                self.assertEqual(e["parts"][-1]["ground"],1)
                self.assertTrue(e["parts"][-1]["q_gap"]>0)

    def test_resume_with_draws(self):
        from phase212.replay import goal
        for m in (2,4):
            b=fixture(100,m)
            rng=np.random.default_rng(16)
            for _ in range(1000):
                b.batch(rng)
            b.flush(100000)
            self.assertEqual(b.max_reuse,int(b.uses[:100].max()))
            self.assertAlmostEqual(b.metrics()["current_goal"],goal(.01,m))
            self.assertEqual(b.quota_hist.sum(),1000)
