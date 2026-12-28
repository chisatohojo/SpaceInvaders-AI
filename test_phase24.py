import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from phase20.agent import Agent, targets, successors
from phase20.common import Progress, read
from phase20.evaluate import discounted, gamma_of, episode
from phase20.train import train, load_checkpoint, snapshot
from phase24 import RUNS, GAMMAS, folder


class GammaTests(unittest.TestCase):
    def test_frame_audit_and_shared_state(self):
        from phase24.shots import describe,diagnose
        from phase24.post import SOURCE,restore,rollout
        run="D1-G0-S1"
        g=next(r for r in read(folder(run)/"games.json")
               if r["kind"]=="L" and r["step"]==1000000)
        result=describe([diagnose((run,"formal",g,None))])
        self.assertEqual(result["hit"],g["kills"])
        self.assertLess(result["launches"],result["instructions"])
        self.assertAlmostEqual(result["mc_error_max"],0)
        self.assertLess(result["G1_retained"],result["G0_retained"])
        self.assertLess(result["G0_retained"],result["G2_retained"])
        state=restore(read(SOURCE/"states.json")[0])
        actual=rollout((run,state,folder(run)/"1000000.npz"))
        expected=read(SOURCE/"matched.json")[0]
        self.assertEqual(dict(actual,run="D1-L0-S1"),expected)

    def test_targets_and_returns(self):
        term=np.array([True,False])
        trunc=~term
        obs=successors(np.zeros((2,2)),term,trunc,
                       {"_final_obs":[True,True],"final_obs":[[7,9],[7,9]]})
        for gamma in GAMMAS.values():
            y=targets(torch.tensor([5.,5.]),torch.tensor(term).float(),
                      torch.tensor(obs),torch.tensor([[3,1],[3,1]]),gamma)
            np.testing.assert_allclose(y.numpy(),[5,5+gamma*7])
            r=[2,0,5,0,0,30]
            np.testing.assert_allclose(list(discounted(r,gamma))[::-1],
                [sum(gamma**j*x for j,x in enumerate(r[i:])) for i in range(len(r))])

    def test_models(self):
        with TemporaryDirectory() as tmp:
            for label,gamma in GAMMAS.items():
                path=Path(tmp)/(label+".npz")
                snapshot(Agent(1,True,loss_id="L0",gamma=gamma),path)
                self.assertEqual(gamma_of(path),gamma)
                args=(path,0,"S",19003000)
                self.assertEqual(episode(args),episode(args))

    def test_resume_gui(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=Progress(root/"status.json",work=root)
            args=("D1-G1-S1",19002200,16,p)
            kw=dict(root=root,work=root,loss_id="L0",gamma=.97)
            p.write(force=True,phase="2.4",states=dict.fromkeys(RUNS,"test"),run=args[0])
            train(*args,stop=10032,**kw)
            for _ in range(2):
                subprocess.run([sys.executable,"-m","phase20.monitor","--status",str(p.path),
                    "--seconds",".4","--shot",str(root/"gui.png")],check=True,timeout=20)
            ck=root/(args[0]+".pt")
            with self.assertRaises(ValueError):
                load_checkpoint(Agent(1,True,loss_id="L0",gamma=.995),ck)
            train(*args,stop=20000,resume=True,**kw)
            a=Agent(1,True,loss_id="L0",gamma=.97)
            first=load_checkpoint(a,ck)
            train(*args,stop=20000,**kw)
            b=Agent(2,True,loss_id="L0",gamma=.97)
            second=load_checkpoint(b,ck)
            self.assertEqual(first["td"],second["td"])
            self.assertEqual(first["games"],second["games"])
            for x,y in zip(a.online.parameters(),b.online.parameters()):
                torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_g0_reproduction(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            run="D1-G0-S1"
            ref=folder(run)
            p=Progress(root/"status.json",work=root)
            train(run,11000000,16,p,stop=50000,root=root,work=root,loss_id="L0",gamma=GAMMAS["G0"])
            for name in ("0000000.npz","0010000.npz","0050000.npz"):
                self.assertEqual(gamma_of(ref/name),GAMMAS["G0"])
                with np.load(root/run/name) as current,np.load(ref/name) as old:
                    for k in old.files:
                        np.testing.assert_array_equal(current[k],old[k])
            self.assertEqual(read(root/run/"td.json"),read(ref/"td.json")[:4])
