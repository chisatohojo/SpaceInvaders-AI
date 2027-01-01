from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch
from phase20.common import read,save
from phase20.train import load_checkpoint,snapshot
from phase20.evaluate import weights,qvalues
from phase29.playback import Playback,infer
from phase214 import condition,MARKS,MILLIONS,PLUS,RESULT
from phase214.progress import Progress
from phase214.learner import Learner
from phase214.evaluate import play,confirm,frames,evaluation_jobs
from phase214.__main__ import learn
from phase214.features import BITS,extra,encode,packed
from phase214.probe import FIXED,frame_check


class FormationTests(unittest.TestCase):
    def test_masks(self):
        for m in range(64):
            r=np.zeros(128,np.uint8)
            r[18:24]=m+192
            r[26]=23
            bits=[(m>>j)&1 for j in range(6)]
            self.assertEqual(BITS[m].tolist(),bits)
            xs=[23+16*j for j,b in enumerate(bits) if b]
            self.assertEqual(extra(r,"O4-X").tolist(),[xs+[0]*(6-len(xs))]*6)
            self.assertEqual(extra(r,"O4-B").tolist(),[[b*255 for b in bits]]*6)

    def test_overflow(self):
        r=np.zeros(128,np.uint8)
        r[18]=33
        for n in (0,176,255):
            r[26]=n
            with self.assertRaises(ValueError):
                extra(r,"O4-X")
        r[26]=175
        self.assertEqual(extra(r,"O4-X")[0,1],255)

    def test_reference(self):
        rows=[frame_check(p,False) for p in FIXED]
        keys="frames decisions kills changes preserved decision_preserved".split()
        self.assertEqual([sum(r[k] for r in rows) for k in keys],[40481,10123,365,21,20,12])
        self.assertEqual(rows[0]["score"],1520)
        self.assertEqual(rows[0]["marked"]["6317"]["rows"][-2:],[[72,104],[56,88,104]])

    def test_order(self):
        r=np.zeros((4,128),np.uint8)
        r[:,26]=[40,56,23,23]
        r[:2,22:24]=[[20,26],[10,13]]
        r[3,18:24]=63
        raw=r.ravel()
        x=packed(raw,"O4-X")
        self.assertEqual(len(x),656)
        np.testing.assert_array_equal(x[:512],raw)
        np.testing.assert_array_equal(x[512:548],x[548:584])
        self.assertFalse(x[584:620].any())
        self.assertTrue(x[620:].all())
        np.testing.assert_array_equal(encode(raw.astype(np.float32)/255,"O4-X"),x.astype(np.float32)/255)
        self.assertFalse(encode(raw.astype(np.float32)/255,"O4-X",True)[512:].any())

    def test_networks(self):
        from phase25.history import initial
        from phase1.env import Invaders
        from phase1.settings import Config
        env=Invaders(Config())
        x=initial(env.reset(seed=18118)[0],4)
        env.close()
        b=Learner(19,1,experiment="O4-B")
        a=Learner(19,1,experiment="O4-X")
        self.assertTrue(torch.equal(a.flat(a.online),a.flat(b.online)))
        self.assertEqual(a.flat(a.online).numel(),101063)
        self.assertFalse(a.online.shared.weight[:,512:].any())
        with TemporaryDirectory() as tmp:
            for agent in (a,b):
                method=agent.method
                run=method+"-S1"
                z=encode(x,method)
                agent.buffer.append(x[None],[1],[12],x[None],[False],[3])
                u,_,_,v,*_=agent.buffer.batch(agent.rng)
                np.testing.assert_array_equal(z,u[0].numpy())
                self.assertTrue(torch.equal(u,v))
                self.assertTrue(torch.equal(agent.online(u),agent.target(v)))
                agent.update()
                self.assertGreater(agent.first["change"],0)
                path=Path(tmp)/run/"0000000.npz"
                snapshot(agent,path)
                save(path.parent/"config.json",dict(agent.config,seed=19,run=run))
                net=weights(path)
                np.testing.assert_allclose(agent.online(torch.from_numpy(z)).detach(),qvalues(net,x),atol=1e-5)
                np.testing.assert_array_equal(infer(net,x)["x"],z)
                np.testing.assert_array_equal(infer(net,x)["q"],qvalues(net,x))
                view=Playback(path,18118)
                self.assertEqual(view.observation,method)
                view.seek(view.frames)
                from phase29.render import Canvas
                c=Canvas()
                c.panel=True
                c.draw(view)
                c.extra=False
                c.draw(view)
                bad=path.parent/"0000001.npz"
                with np.load(path) as f:
                    np.savez(bad,**dict(dict(f),step=1,observation="O4-X" if agent is b else "O4-B"))
                with self.assertRaises(ValueError):
                    weights(bad)

    def test_jobs(self):
        for ds,n,marks in [("formal",780,[*MILLIONS,100000]),("independent",1200,[*MILLIONS,100000]),
                           ("validation",1060,MARKS),("plus",2000,[0,5000000]),("ablation",200,[0,5000000])]:
            self.assertEqual(len(evaluation_jobs("O4-B-S1",ds,marks)),n)
            with self.assertRaises(ValueError):
                evaluation_jobs("O1-S1",ds,range(10000000))
        from unittest.mock import patch
        with patch("phase214.evaluate.SEEDS",{"S":range(100),"L":range(30)}):
            with self.assertRaises(ValueError):
                evaluation_jobs("O1-S1","formal",[0])
        with self.assertRaises(ValueError):
            evaluation_jobs("O1-S1","train",[0])

    def test_follow(self):
        from phase214 import OLD
        old=next(x for x in read(OLD/"M1-S1/games.json") if x["clears"] and x["kind"]=="S")
        x=play(("O1-S1","formal",old["step"],"S",old["seed"]))
        y=play(("O1-S1","follow",old["step"],"L",old["seed"],x["first"],x["moves"]))
        confirm(x,y)
        self.assertTrue(all(x[k]==v for k,v in old.items() if k!="run"))
        self.assertLess(frames(y)["mc_error"],1e-8)
        self.assertIn(6317, self.changes())

    def changes(self):
        v=Playback(FIXED[0])
        v.jumps()
        return v.changes

    def test_monitor(self):
        with TemporaryDirectory() as tmp:
            p=Progress(work=Path(tmp))
            p.stage(1,10,"O4-X-S1","test",4)
            self.assertEqual((p.data["phase"],p.data["method"],p.data["width"]),("2.14","O4-X",656))

    def test_resume(self):
        run="O4-X-S1"
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            def trial(root,n,resume=False):
                root.mkdir(exist_ok=True)
                p=Progress(work=root)
                learn(run,18009714,p,0,root,root,n,resume)
                a=Learner(18009714,16,experiment=condition(run))
                m=load_checkpoint(a,root/(run+".pt"))
                return a,m
            trial(base/"a",10080)
            with self.assertRaises(ValueError):
                load_checkpoint(Learner(18009714,16,experiment="O4-B"),base/"a"/(run+".pt"))
            a,m=trial(base/"a",12000,True)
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
