from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch
from phase20.agent import targets
from phase20.train import load_checkpoint
from phase29.__main__ import learn
from phase29.progress import Progress
from phase29.learner import Learner
from phase29.replay import Tree,Prioritized,beta


class PERTests(unittest.TestCase):
    def test_block(self):
        from phase20.common import save,read
        b=Prioritized(77,40)
        rng=np.random.default_rng(5)
        obs=np.zeros((16,512))
        b.labels=[12]*16
        for i in range(4):
            b.step=100000
            b.append(obs,[0]*16,[0]*16,obs,[False]*16,[3]*16)
            b.batch(rng)
        b.flush()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"per.json"
            save(path,b.blocks)
            row=read(path)[0]
            self.assertEqual(row["sampled"][2],128)
            self.assertEqual(sum(row["reuse_evicted"]),24)
            self.assertEqual(sum(row["weight_hist"]),128)
            self.assertEqual(sum(row["priority_hist"]),40)

    def test_watch(self):
        from phase29.playback import Playback
        from phase29.render import Canvas
        from phase20.evaluate import qvalues
        c=Canvas()
        for p,k in [(27,"formal_perfect"),(28,"formal_perfect"),(28,"formal_highest"),(28,"train_highest")]:
            t=Playback(f"research/phase{p}/replays/{k}.json")
            t.seek(t.frames)
            t.seek(45)
            if t.net:
                np.testing.assert_array_equal(t.values["q"],qvalues(t.net,t.values["x"]))
            else:
                self.assertIsNone(t.values)
            for i in range(3):
                c.only=i==1
                c.density=i
                c.numbers=i!=0
                self.assertEqual(c.draw(t).get_size(),(1920,1080))

    def test_frequency(self):
        rng=np.random.default_rng(723)
        for alpha in (.6,0):
            t=Tree(7,alpha)
            p=np.array([.1,1.,4.,8.])
            t.put(np.arange(4),p)
            prob=p**alpha/t.sum[1]
            self.assertAlmostEqual(prob.sum(),1)
            idx,w=t.draw(rng,200000,0)
            self.assertTrue((idx<4).all() and (w==1).all())
            np.testing.assert_allclose(np.bincount(idx)/len(idx),prob,atol=.004)
            idx,w=t.draw(rng,32,1)
            np.testing.assert_allclose(w,(4*prob[idx])**-1/(4*prob.min())**-1)
        self.assertEqual([beta(s) for s in (0,10000,2505000,5000000)],[.4,.4,.7,1])

    def test_overwrite(self):
        b=Prioritized(1,3)
        obs=np.zeros((1,512))
        b.labels=[3]
        for n in range(3):
            b.append(obs,[1],[1],obs,[False],[3])
        b.tree.update(np.array([0,0,1]),[4,-3,2])
        self.assertEqual(b.tree.high[1],4.000001)
        b.tree.update(np.array([0]),[.7])
        b.append(obs,[0],[1],obs,[False],[1])
        self.assertEqual(b.tree.p[0],2.000001)
        self.assertEqual(b.uses[0],0)
        for v in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                b.tree.update(np.array([1]),[v])
        a=np.random.default_rng(42)
        b.batch(a)
        c=np.random.default_rng(42)
        c.integers(0,3,size=32)
        self.assertEqual(c.bit_generator.state,a.bit_generator.state)
        x=torch.arange(32.).requires_grad_()
        loss=b.weighted_loss(x,torch.zeros(32))
        self.assertEqual(loss.item(),(b.w*(x-.5).clamp(min=0)).mean().item())
        self.assertEqual(b.tree.high[1],31.000001)

    def test_queues(self):
        a=Learner(7,2)
        obs=np.zeros((2,128),np.float32)
        obs[:,17]=6/255
        a.begin(obs)
        for j in range(3):
            a.events({"lost":np.array([int(j==2),0])})
            a.observe(np.array([0,0]),np.array([j+1,j+1]),obs,obs,np.array([j==2,False]),np.array([False,j==2]))
        np.testing.assert_array_equal(a.buffer.tags[:6],[140]*3+[12]*3)
        np.testing.assert_array_equal(a.buffer.data[4][:6],[1]*3+[0]*3)
        self.assertAlmostEqual(a.buffer.data[2][0],1+.99*2+.99**2*3,places=5)
        q=torch.tensor([[1.,4.]]*2)
        y=targets(torch.ones(2),torch.tensor([0.,1.]),q,q.flip(1),.99**3)
        torch.testing.assert_close(y,torch.tensor([1+.99**3,1.]))

    def test_resume(self):
        with TemporaryDirectory() as tmp:
            def run(tag,stop,resume=False):
                root=Path(tmp)/tag
                learn("pilot",18009902,Progress(work=root),0,root,root,stop,resume)
                return root/"pilot.pt"
            x=run("x",11200)
            run("y",10400)
            y=run("y",11200,True)
            a,b=[Learner(18009902,16) for i in range(2)]
            m,n=load_checkpoint(a,x),load_checkpoint(b,y)
            self.assertEqual(m["prefixes"],n["prefixes"])
            self.assertEqual(a.actions,b.actions)
            self.assertEqual(a.samples,b.samples)
            np.testing.assert_array_equal(a.buffer.tree.sum,b.buffer.tree.sum)
            np.testing.assert_array_equal(a.buffer.drawn,b.buffer.drawn)
            for _ in range(10):
                a.buffer.batch(a.rng)
                b.buffer.batch(b.rng)
                np.testing.assert_array_equal(a.buffer.i,b.buffer.i)
            for left,right in [(a.online,b.online),(a.target,b.target)]:
                for u,v in zip(left.parameters(),right.parameters(),strict=True):
                    self.assertTrue(torch.equal(u,v))
