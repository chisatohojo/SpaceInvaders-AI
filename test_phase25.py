from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
import unittest
import numpy as np
import torch

from phase20.agent import targets,successors
from phase20.train import train,load_checkpoint,snapshot
from phase20.common import Progress,read
from phase20.evaluate import episode,temporal_of
from phase25 import RUNS,folder
from phase25.gui import launch
from phase25.learner import TemporalAgent
from phase25.history import initial,advance,transition


def frames(t):
    return np.tile(np.arange(16,dtype=np.float32)[:,None]+t*16,(1,128))/255


class TemporalTests(unittest.TestCase):
    def test_stack_and_resets(self):
        h=initial(frames(0),4)
        for j in range(4):
            np.testing.assert_array_equal(h[:,128*j:128*(j+1)],frames(0))
        for t in range(1,5):
            h=advance(h,frames(t))
        for j in range(4):
            np.testing.assert_array_equal(h[:,128*j:128*(j+1)],frames(j+1))
        done=np.arange(16)%2==0
        tail,live=transition(h,frames(5),frames(8),done)
        np.testing.assert_array_equal(tail[:,-128:],frames(5))
        np.testing.assert_array_equal(live[done],initial(frames(8)[done],4))
        np.testing.assert_array_equal(live[~done],tail[~done])

    def test_returns_and_boundaries(self):
        a=TemporalAgent(1,16,4,3)
        a.begin(frames(0))
        for t in (1,2,3):
            term=np.zeros(16,bool)
            trunc=term.copy()
            if t==2:
                term[0]=True
                trunc[1]=True
            new=frames(t)
            new[term|trunc]=frames(10)[term|trunc]
            final=successors(new,term,trunc,{"final_obs":frames(t),"_final_obs":term|trunc})
            a.observe(np.arange(16)%6,np.arange(16)*10+t,final,new,term,trunc)
        s,act,r,ns,end,k=a.buffer.data
        self.assertEqual(s.dtype,np.uint8)
        self.assertEqual(a.steps,48)
        self.assertEqual(a.buffer.total,18)
        self.assertEqual(len(a.pending),30)
        np.testing.assert_array_equal(end[:5],[1,1,0,0,0])
        np.testing.assert_array_equal(k[:5],[2,1,2,1,3])
        np.testing.assert_array_equal(ns[:5,-1],[32,32,33,33,50])
        np.testing.assert_array_equal(np.rint(a.history[1,::128]*255),[161,161,161,49])
        expected=[1+.99*2,2,11+.99*12,12,21+.99*22+.99**2*23]
        np.testing.assert_allclose(r[:5],expected)
        y=targets(torch.tensor(r[:5]),torch.tensor(end[:5]),torch.tensor([[7.,9.]]*5),
                  torch.tensor([[3.,1.]]*5),a.factors[torch.tensor(k[:5]).long()])
        np.testing.assert_allclose(y.numpy(),np.array(expected)+[0,0,7*.99**2,7*.99,7*.99**3])
        self.assertEqual([x[2] for x in a.pending.queues[0]],[3.])

    def test_resume(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            run="T1-N1-S1"
            p=Progress(root/"status.json",work=root)
            args=(run,19002500,16,p)
            kw=dict(root=root,work=root,loss_id="L0",gamma=.99,temporal=(4,3))
            train(*args,stop=10032,**kw)
            path=root/(run+".pt")
            for dims in ((1,3),(4,1)):
                with self.assertRaises(ValueError):
                    load_checkpoint(TemporalAgent(1,16,*dims),path)
            train(*args,stop=20000,resume=True,**kw)
            a=TemporalAgent(1,16,4,3)
            m=load_checkpoint(a,path)
            train(*args,stop=20000,**kw)
            b=TemporalAgent(1,16,4,3)
            n=load_checkpoint(b,path)
            self.assertEqual(a.updates,2500)
            self.assertEqual(a.steps,20000)
            self.assertEqual(a.counts(),b.counts())
            self.assertEqual(m["games"],n["games"])
            self.assertEqual(m["td"],n["td"])
            np.testing.assert_array_equal(a.history,b.history)
            for u,v in zip(a.buffer.data,b.buffer.data):
                np.testing.assert_array_equal(u,v)
            for x,y in zip(a.online.parameters(),b.online.parameters()):
                torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_model_and_common_state(self):
        from phase23.post import capture,rollout
        self.assertEqual(temporal_of(folder("T0-N0-S1")/"1000000.npz"),(1,1))
        with TemporaryDirectory() as temp:
            root=Path(temp)
            path=root/"1000000.npz"
            a=TemporalAgent(1,16,4,3)
            snapshot(a,path)
            self.assertEqual(temporal_of(path),(4,3))
            self.assertEqual(sum(x.numel() for x in a.online.parameters()),82950)
            args=(path,1000000,"L",19002555)
            self.assertEqual(episode(args),episode(args))
            state=capture(19002555)
            from agent import game
            from phase23.post import ACTIONS
            from phase20.evaluate import weights,qvalues
            e=game(state["seed"])
            ram=[]
            for action in state["prefix"]:
                e.act(ACTIONS[action])
                ram.append(e.getRAM().copy())
            real=np.concatenate(ram[-4:]).astype(np.float32)/255
            self.assertEqual(rollout(("test",state,path))["q"],float(qvalues(weights(path),real).max()))

    def test_gui(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            p=Progress(root/"status.json",work=root)
            p.write(force=True,phase="2.5",states=dict.fromkeys(RUNS,"test"),run="T1-N1-S1",
                    history_length=4,n_step=3)
            def start(name,seconds):
                return launch("--status",p.path,"--seconds",seconds,"--shot",root/(name+".png"))
            first=start("first",3)
            for i in range(100):
                if (root/"first.png").exists():
                    break
                sleep(.1)
            self.assertTrue((root/"first.png").exists())
            self.assertEqual(start("duplicate",.3).wait(15),0)
            self.assertFalse((root/"duplicate.png").exists())
            self.assertEqual(first.wait(15),0)
            self.assertEqual(start("again",.4).wait(15),0)
            self.assertTrue((root/"again.png").exists())
