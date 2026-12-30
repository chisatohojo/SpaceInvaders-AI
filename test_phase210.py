import unittest
import os
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch
from phase29.replay import Tree
from phase210 import model,ALPHA
from phase210.learner import Learner
from phase210.__main__ import learn
from phase210.progress import Progress
from phase20.train import load_checkpoint


class AlphaTests(unittest.TestCase):
    def test_draw(self):
        for a in ALPHA.values():
            t=Tree(11,a)
            p=np.arange(1.,6.)
            t.put(np.arange(5),p)
            prob=p**a/sum(p**a)
            idx,w=t.draw(np.random.default_rng(15),200000,.73)
            np.testing.assert_allclose(np.bincount(idx)/len(idx),prob,atol=.004)
            np.testing.assert_allclose(w,(prob.min()/prob[idx])**.73)
            if not a:
                self.assertTrue(np.all(w==1))

    def test_p1_reference(self):
        # Frozen Phase 2.9 weights were generated without the raw-gradient probe.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run="M1-P1-S1"
            learn(run,11000000,Progress(work=root),0,root,root,50000)
            for step in (0,10000,50000):
                with np.load(model(run,step)) as ref,np.load(root/run/f"{step:07d}.npz") as now:
                    for k in ref.files:
                        np.testing.assert_array_equal(ref[k],now[k])
            a=Learner(11000000,16,per_id="P1")
            load_checkpoint(a,root/(run+".pt"))
            import hashlib
            self.assertEqual(hashlib.sha256(a.actions).hexdigest(),
                "f6fc48c32fc2008f64207e2a97d410309ee9f5d895bb80b3b6cb0fe00749959c")
            self.assertEqual(len(a.samples),40)
            self.assertGreater(a.samples[-1]["raw_grad"],0.)

    def equal(self,a,b):
        if isinstance(a,dict):
            self.assertEqual(set(a),set(b))
            for k in a:
                self.equal(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            for i,j in zip(a,b,strict=True):
                self.equal(i,j)
        elif torch.is_tensor(a):
            self.assertTrue(torch.equal(a,b))
        elif isinstance(a,np.ndarray):
            np.testing.assert_array_equal(a,b)
        else:
            self.assertEqual(a,b)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(name,n,resume=False):
                root=Path(tmp)/name
                learn("M1-P2-S1",18009912,Progress(work=root),0,root,root,n,resume)
                return root/"M1-P2-S1.pt"
            x=run("a",12000)
            run("b",11008)
            y=run("b",12000,True)
            a,b=[Learner(18009912,16,per_id="P2") for _ in range(2)]
            m,n=load_checkpoint(a,x),load_checkpoint(b,y)
            self.equal([m[k] for k in ("games","seeds","prefixes","obs","td")],
                       [n[k] for k in ("games","seeds","prefixes","obs","td")])
            for k in ("online","target","optimizer","rng","torch_rng","history","actions","samples","per_beta"):
                self.equal(a.state()[k],b.state()[k])
            self.equal(vars(a.buffer.tree),vars(b.buffer.tree))
            self.equal(a.buffer.data,b.buffer.data)
            self.equal(a.buffer.random.bit_generator.state,b.buffer.random.bit_generator.state)
            for _ in range(16):
                a.buffer.batch(a.rng)
                b.buffer.batch(b.rng)
                self.equal(a.buffer.i,b.buffer.i)
            with self.assertRaises(ValueError):
                load_checkpoint(Learner(18009912,16,per_id="P3"),x)
            a.buffer.tree.alpha=.6
            with self.assertRaises(ValueError):
                a.state()

    def test_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=Progress(work=root)
            p.write(force=True,total=10000000,step=5000000,cumulative=100000000,alpha=.2,
                     milestone="2026-12-31T00:00:00+09:00",effective=29.)
            for i in range(2):
                shot=root/f"{i}.png"
                subprocess.run([sys.executable,"-m","phase20.monitor","--status",str(p.status),
                    "--shot",str(shot),"--seconds","0.12"],env=dict(os.environ,SDL_VIDEODRIVER="dummy"),check=True)
                self.assertTrue(shot.exists())
