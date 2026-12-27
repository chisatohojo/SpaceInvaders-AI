import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from phase1.env import Invaders, structured
from phase1.episodes import replay
from phase1.settings import Config
from phase20.agent import Agent, Buffer
from phase20.common import Progress, O2_SETTINGS, read
from phase20.evaluate import episode, qvalues, weights, observation_of, save_trace
from phase20.train import train, load_checkpoint, snapshot
from phase20.workers import vector


class O2Tests(unittest.TestCase):
    def test_reach_and_empty_denominators(self):
        from phase21.analysis import reach
        games=[dict(kills=k,clears=int(k==36)) for k in (18,30,33,35,36)]
        rest=[dict(kills=0,clears=0)]*295
        rows=reach(games+rest,"D0-O2","Final")
        self.assertEqual(len(rows),17)
        self.assertEqual([r["rate"] for r in rows[-4:]],[4/5,1/4,1/3,1/2])
        self.assertIsNone(reach(rest+[rest[0]]*5,"D0-O2","Final")[-1]["rate"])

    def test_posthoc_at_frame_resolution(self):
        from phase21.diagnostics import jobs, inspect
        g,losses=inspect(next(jobs()))
        self.assertLess(g["mc_abs_error"],1e-9)
        self.assertTrue(g["ground"])
        self.assertTrue(losses[0]["nearby"])
        self.assertFalse(losses[-1]["marker"])
        self.assertEqual(losses[-1]["lost"],2)

    def test_precision(self):
        e=Invaders(Config(observation="O2"))
        obs,_=e.reset(seed=19000000)
        for _ in range(250):
            nxt,*_=e.step(1)
            if e.remaining==35:
                break
        self.assertEqual(e.remaining,35)
        self.assertEqual(nxt.shape,(264,))
        self.assertEqual(nxt.dtype,np.float32)
        self.assertTrue(np.array_equal(nxt,structured(e.ram,e.lives,e.stage)))
        b=Buffer(2,"O2")
        self.assertEqual(b.data[0].dtype,np.float32)
        self.assertFalse(np.array_equal(nxt,np.rint(nxt*255)/255))
        b.append(obs[None], [1], [15], nxt[None], [False])
        s,a,r,ns,t=b.batch(np.random.default_rng(42))
        np.testing.assert_array_equal(s.numpy(),np.tile(obs,(32,1)))
        np.testing.assert_array_equal(ns.numpy(),np.tile(nxt,(32,1)))
        self.assertEqual(r.tolist(),[15.]*32)
        e.close()

    def test_lanes_and_replay(self):
        v=vector([19000001,19000002],[[],[]],"O2")
        e=Invaders(Config(observation="O2"))
        try:
            obs,_=v.reset()
            current,_=e.reset(seed=19000001)
            for i in range(65):
                np.testing.assert_array_equal(obs[0],current)
                current,*_=e.step(i%6)
                obs,*_=v.step([i%6,2])
        finally:
            v.close()
            e.close()
        a=Agent(19000001,True,observation="O2")
        self.assertEqual(sum(p.numel() for p in a.online.parameters()),51206)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.npz"
            snapshot(a,path)
            net=weights(path)
            self.assertEqual(observation_of(net),"O2")
            np.testing.assert_allclose(qvalues(net,current),
                a.online(torch.from_numpy(current)).detach().numpy(),atol=1e-5)
            row=episode((path,0,"S",19000003))
            p=Path(tmp)/"trace.json"
            save_trace(p,row,"test",path)
            self.assertEqual(read(p)["config"]["observation"],"O2")
            self.assertEqual(replay(p)["score"],row["score"])

    def test_o1_preserved(self):
        base=Path("research/phase20/D0-S1")
        expected=next(r for r in read(base/"games.json") if r["kind"]=="S" and r["step"]==1000000)
        actual=episode((base/"1000000.npz",1000000,"S",expected["seed"]))
        actual.pop("moves")
        self.assertEqual(actual,expected)

    def test_checkpoint_and_gui(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            progress=Progress(root/"progress.json",observation="O2",work=root)
            progress.write(force=True,run="D1-O2-S1")
            args=("D1-O2-trial",19000000,16,progress)
            opts=dict(root=root,work=root,observation="O2")
            train(*args,stop=10016,**opts)
            for _ in range(2):
                subprocess.run([sys.executable,"-m","phase20.monitor","--status",str(progress.path),
                                "--seconds",".3","--shot",str(root/"gui.png")],check=True,timeout=15)
            self.assertEqual(read(progress.path)["observation"],"O2")
            self.assertEqual(read(progress.path)["phase"],"2.1")
            train(*args,stop=10032,resume=True,**opts)
            a=Agent(19000000,True,observation="O2")
            first=load_checkpoint(a,root/"D1-O2-trial.pt")
            self.assertEqual(a.updates,8)
            self.assertEqual(first["obs"].shape,(16,264))
            del a.buffer
            train(*args,stop=10032,**opts)
            b=Agent(19000000,True,observation="O2")
            second=load_checkpoint(b,root/"D1-O2-trial.pt")
            np.testing.assert_array_equal(first["obs"],second["obs"])
            for x,y in zip(a.online.parameters(),b.online.parameters()):
                torch.testing.assert_close(x,y,atol=0,rtol=0)
            self.assertEqual(first["games"],second["games"])
