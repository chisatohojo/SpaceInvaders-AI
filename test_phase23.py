import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from phase20.agent import Agent,objective
from phase20.common import LOSSES,LOSS_RUNS,Progress,read
from phase20.evaluate import episode,loss_of,moments
from phase20.train import train,snapshot,load_checkpoint
from phase22.td import Window,describe


class LossTests(unittest.TestCase):
    def test_shared_states_and_correlation(self):
        from phase23.post import capture,reconstruct
        from phase23.analysis import value_stats
        from multiprocessing import get_context
        with get_context("spawn").Pool(2) as pool:
            d=pool.apply(capture,(19004280,))
        a,b=reconstruct(d),reconstruct(d)
        for act in [11,12,1,3,4]*8:
            self.assertEqual(a.act(act),b.act(act))
            np.testing.assert_array_equal(a.getRAM(),b.getRAM())
        out=value_stats([moments([3.,4.],[2.,3.]),moments([5.],[4.])])
        for k in ("bias","mae","rmse","correlation"):
            self.assertAlmostEqual(out[k],1.)
        self.assertIsNone(value_stats([moments([1,1],[2,3])])["correlation"])

    def test_objective_and_gradient(self):
        a=np.array([-200.,-16.,-1.,0.,1.,5.,16.,30.])
        for code,beta in [("L0",1),("L1",16),("L2",None)]:
            x=torch.tensor(a,requires_grad=True)
            loss=objective(x,torch.zeros_like(x),code)
            loss.backward()
            expected=np.where(abs(a)<beta,a*a/(2*beta),abs(a)-beta/2) if beta else a*a
            derivative=np.clip(a/beta,-1,1) if beta else 2*a
            self.assertAlmostEqual(loss.item(),expected.mean())
            np.testing.assert_allclose(x.grad.numpy(),derivative/len(a))
            stats=describe(a,np.zeros_like(a),code)
            self.assertAlmostEqual(stats["loss"],expected.mean())
            self.assertAlmostEqual(stats["derivative"],abs(derivative).mean())
            self.assertEqual(stats["above1"],5)
            self.assertEqual(stats["above16"],2)
            self.assertEqual(stats["linear"],{1:5,16:2,None:None}[beta])
            self.assertAlmostEqual(stats["p99"],np.percentile(abs(a),99))

    def test_window(self):
        for code in LOSSES:
            w=Window(code)
            for n in (9.,10.,11.):
                x=torch.tensor([0.,5.,30.,200.,3.,0.,0.,0.]*4)
                w.add(torch.zeros(32),x,x,n,0.)
            r=w.flush(20000)
            self.assertEqual(r["clipped"],1)
            self.assertEqual(r["clip_rate"],1/3)
            self.assertEqual([r[k]["n"] for k in ("all","scored","zero","regular","bonus","other")],
                             [96,48,48,24,12,12])
            self.assertAlmostEqual(r["all"]["batch_derivative"],r["all"]["derivative"]/32)

    def test_resume_and_gui(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=Progress(root/"status.json",work=root)
            args=("D1-L2-test",19002000,16,p)
            kw=dict(root=root,work=root,loss_id="L2")
            p.write(force=True,phase="2.3",states=dict.fromkeys(LOSS_RUNS,"test"),run="D1-L2-S1")
            train(*args,stop=10032,**kw)
            for _ in range(2):
                subprocess.run([sys.executable,"-m","phase20.monitor","--status",str(p.path),
                    "--seconds",".4","--shot",str(root/"gui.png")],check=True,timeout=20)
            self.assertTrue((root/"gui.png").is_file())
            ck=root/"D1-L2-test.pt"
            with self.assertRaises(ValueError):
                load_checkpoint(Agent(1,True,loss_id="L0"),ck)
            train(*args,stop=20000,resume=True,**kw)
            a=Agent(1,True,loss_id="L2")
            first=load_checkpoint(a,ck)
            train(*args,stop=20000,**kw)
            b=Agent(2,True,loss_id="L2")
            second=load_checkpoint(b,ck)
            self.assertEqual(first["td"],second["td"])
            self.assertEqual(first["games"],second["games"])
            self.assertIsNone(first["td"][0]["all"]["linear_rate"])
            for x,y in zip(a.online.parameters(),b.online.parameters()):
                torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_snapshot_and_value(self):
        with TemporaryDirectory() as tmp:
            for lid in LOSSES:
                path=Path(tmp)/f"{lid}.npz"
                a=Agent(19002001,True,loss_id=lid)
                snapshot(a,path)
                self.assertEqual(loss_of(path),lid)
                args=(path,0,"S",19003000)
                row=episode(args)
                self.assertEqual(row,episode(args))
                self.assertAlmostEqual(row["values"]["q"]/row["steps"],row["q"])
                self.assertAlmostEqual(row["values"]["mc"]/row["steps"],row["mc"])
        v=moments([1.,2.],[2.,4.])
        self.assertEqual(v["squared_error"],5)
        self.assertEqual(v["abs_error"],3)

    def test_diagnostic(self):
        with TemporaryDirectory() as tmp,patch.object(Agent,"act",side_effect=FloatingPointError("NaN")):
            root=Path(tmp)
            p=Progress(root/"status.json",work=root)
            with self.assertRaises(FloatingPointError):
                train("D1-L1-test",19002005,1,p,stop=1,root=root,work=root,loss_id="L1")
            self.assertEqual(read(root/"D1-L1-test/nonfinite.json")["error"],"NaN")
