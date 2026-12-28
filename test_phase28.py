import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
import numpy as np

from phase20.agent import targets
from phase20.common import read,save
from phase20.evaluate import episode,weights,qvalues,save_trace
from phase20.train import snapshot,load_checkpoint
from phase25.learner import Pending,Replay
from phase28 import CONFIG,model,MARKS
from phase28.__main__ import learn
from phase28.learner import Learner,Dueling,parameters
from phase28.progress import Progress


class DuelingTests(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(parameters(),{"M0":82950,"M1":82631})
        v=torch.tensor([[2.],[4.]])
        a=torch.tensor([[1.,2.,3.,4.,5.,6.],[10.,12.,16.,20.,22.,28.]])
        q=Dueling.combine(v,a)
        torch.testing.assert_close(q.mean(-1,keepdim=True),v)
        torch.testing.assert_close(q,v+(a-a.mean(-1,keepdim=True)))
        torch.testing.assert_close(q,Dueling.combine(v,a+torch.tensor([[7.],[-4.]])))

    def test_grad_and_targets(self):
        agent=Learner(3,16)
        agent.online(torch.rand(32,512))[:,3].sum().backward()
        for layer in agent.online.children():
            self.assertGreater(sum(x.grad.norm().item() for x in layer.parameters()),0)
        with torch.no_grad():
            agent.online.shared.bias.add_(1)
        agent.sync()
        self.assertIsInstance(agent.target,Dueling)
        for p,t in zip(agent.online.parameters(),agent.target.parameters()):
            self.assertTrue(torch.equal(p,t))
            self.assertFalse(t.requires_grad)
        pred=targets(torch.ones(2),torch.tensor([0.,1.]),torch.tensor([[2.,8.],[4.,9.]]),
                     torch.tensor([[7.,2.],[7.,2.]]),.99**3)
        torch.testing.assert_close(pred,torch.tensor([1+2*.99**3,1.]))
        buf=Replay(512)
        pending=Pending(2,3,.99)
        obs=np.zeros((2,512),np.float32)
        for i in range(3):
            pending.push(buf,obs,[0,1],[i+1,i+1],obs,[i==2,False],[False,i==2])
        self.assertEqual(buf.total,6)
        self.assertEqual(len(pending),0)
        self.assertAlmostEqual(buf.data[2][0],1+.99*2+.99**2*3,places=5)
        np.testing.assert_array_equal(buf.data[4][:6],[1,1,1,0,0,0])

    def test_inference(self):
        self.assertEqual(len(MARKS),53)
        with TemporaryDirectory() as tmp:
            a=Learner(12,16)
            p=Path(tmp)/"0000000.npz"
            snapshot(a,p)
            net=weights(p)
            obs=np.random.default_rng(8).random(512,dtype=np.float32)
            np.testing.assert_allclose(qvalues(net,obs),a.online(torch.from_numpy(obs)).detach().numpy(),atol=1e-6)
            for name,path in [("M0-S1",model("M0-S1",0)),("M1-S1",p)]:
                g=episode((path,0,"S",30000000))
                out=Path(tmp)/(name+".json")
                save_trace(out,g,name,path)
                self.assertEqual(read(out)["architecture"],name[:2])

    def test_resume(self):
        with TemporaryDirectory() as tmp:
            def run(tag,stop,resume=False):
                w=Path(tmp)/tag
                learn("pilot",18009901,Progress(work=w),0,w,w,stop,resume)
                return w/"pilot.pt"
            x=run("x",11200)
            run("y",10400)
            y=run("y",11200,True)
            a=Learner(18009901,16)
            b=Learner(18009901,16)
            m=load_checkpoint(a,x)
            n=load_checkpoint(b,y)
            self.assertEqual(m["games"],n["games"])
            self.assertEqual(m["prefixes"],n["prefixes"])
            self.assertEqual(a.actions,b.actions)
            self.assertEqual(a.samples,b.samples)
            self.assertEqual(len(a.samples),1)
            self.assertLessEqual(a.samples[0]["grad_post"],10.0001)
            for first,second in [(a.online,b.online),(a.target,b.target)]:
                for u,v in zip(first.parameters(),second.parameters()):
                    self.assertTrue(torch.equal(u,v))
            b.config=dict(CONFIG,architecture="M0")
            with self.assertRaises(ValueError):
                load_checkpoint(b,x)

    def test_monitor(self):
        with TemporaryDirectory() as tmp:
            p=Progress(work=Path(tmp))
            p.write(force=True,run="M1-S1",v=12.5,adv_sd=.45,step=3456789,total=3456789)
            for i in range(2):
                out=Path(tmp)/f"{i}.png"
                subprocess.run([sys.executable,"-m","phase20.monitor","--shot",str(out),
                    "--status",str(p.status),"--seconds","0.15"],check=True,env=dict(os.environ,SDL_VIDEODRIVER="dummy"))
                self.assertTrue(out.exists())
