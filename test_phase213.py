from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch
from phase1.env import Invaders,shape_reward
from phase1.settings import Config
from phase1.episodes import replay
from phase20.common import read,save
from phase20.evaluate import reward_of,penalty_of,save_trace
from phase20.train import load_checkpoint,snapshot
from phase20.workers import vector
from phase20.agent import successors
from phase25.learner import Replay,Pending
from phase29.playback import Playback
from phase213 import condition
from phase213.progress import Progress
from phase213.learner import Learner
from phase213.evaluate import play,confirm,frames
from phase213.__main__ import learn

FIXED=Path("research/phase212/replays/independent_kills.json")


class PenaltyTests(unittest.TestCase):
    def test_evaluation_ranges(self):
        from phase213.evaluate import evaluation_jobs
        from phase213 import MILLIONS,PLUS
        for ds,n,bases in [("formal",780,(30000000,31000000)),("independent",1200,(53100000,53200000)),
                           ("plus",2000,(53300000,))]:
            steps=[100000,5000000] if ds=="plus" else [*MILLIONS,100000]
            jobs=evaluation_jobs("R0-S1",ds,steps)
            self.assertEqual(len(jobs),n)
            expected=set(PLUS) if ds=="plus" else set(range(bases[0],bases[0]+100))|set(
                range(bases[1],bases[1]+(30 if ds=="formal" else 100)))
            self.assertEqual({j[-1] for j in jobs},expected)
            self.assertTrue(all(j[-2] in ("S","L") for j in jobs))

    def test_rewards(self):
        for c in (25,50):
            cfg=Config(reward="R2",life_penalty=c)
            for start,end,delta in [(2,2,10),(2,1,20),(3,0,0),(1,2,0),(1,0,0)]:
                loss=max(0,start-end)
                self.assertEqual(shape_reward(cfg,delta,loss),delta-c*loss)
        self.assertEqual(shape_reward(Config(),25,3),25)

    def test_fixed(self):
        d=read(FIXED)
        for c,total in [(0,1110),(25,1035),(50,960)]:
            e=Invaders(Config(reward="R2" if c else "R0",life_penalty=c))
            e.reset(seed=d["seed"])
            rewards=[]
            loss=[]
            for a in d["actions"]:
                _,r,_,_,info=e.step(a)
                if info["life_lost"]:
                    loss.append(e.steps)
                rewards.append(r)
            self.assertEqual((e.episode_seed,e.steps,e.frames,e.score,e.kills),(52200037,1979,7913,1110,66))
            self.assertEqual(sum(rewards),total)
            self.assertEqual(loss,[564,1290,1979])
            self.assertEqual(rewards[-3:],[0,0,-c])
            e.close()
        v=Playback(FIXED)
        self.assertEqual([v.jumps()[k] for k in ("last","last_hit","last_loss")],[7714,7785,7913])

    def test_boundaries(self):
        for timeout in (False,True):
            pending=Pending(1,3,.99)
            buf=Replay(512,4)
            obs=np.zeros((1,512),np.float32)
            for i in range(3):
                obs[0,-128+17]=[1,0,36][i]/255
                pending.push(buf,obs,[1],[-50 if i==2 else 0],obs,[i==2 and not timeout],[i==2 and timeout])
            np.testing.assert_allclose(buf.data[2][:3],[-49.005,-49.5,-50],atol=.00001)
            self.assertEqual(buf.data[4][:3].tolist(),[int(not timeout)]*3)
            self.assertEqual(buf.data[5][:3].tolist(),[3,2,1])
            self.assertEqual(buf.data[0][:3,-128+17].tolist(),[1,0,36])

    def test_auto_reset(self):
        g=read(FIXED)
        v=vector([g["seed"]],[g["actions"][:-1]],reward="R2",tracking=True,life_penalty=25)
        try:
            v.reset()
            obs,r,t,u,info=v.step([g["actions"][-1]])
            self.assertEqual((r[0],t[0],u[0]),(-25,True,False))
            final=info["final_info"]
            self.assertEqual([final[k][0] for k in ("lost","score","losses","reward_sum")],[1,1110,3,1035])
            self.assertFalse(np.array_equal(successors(obs,t,u,info),obs))
        finally:
            v.close()

    def test_metadata(self):
        with TemporaryDirectory() as tmp:
            a=Learner(10,2,experiment="R2-25")
            f=Path(tmp)/"0000000.npz"
            snapshot(a,f)
            self.assertEqual((reward_of(f),penalty_of(f)),("R2",25))
            for i,bad in enumerate([{},dict(life_penalty=50)]):
                path=Path(tmp)/f"{i}.npz"
                np.savez(path,reward="R2",condition="R2-25",**bad)
                with self.assertRaises(ValueError):
                    reward_of(path)

    def test_resume(self):
        run="R2-25-S1"
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            def trial(root,n,resume=False):
                root.mkdir(exist_ok=True)
                p=Progress(work=root)
                learn(run,18009713,p,0,root,root,n,resume)
                a=Learner(18009713,16,experiment=condition(run))
                m=load_checkpoint(a,root/(run+".pt"))
                return a,m
            trial(base/"a",10080)
            with self.assertRaises(ValueError):
                load_checkpoint(Learner(18009713,16,experiment="R2-50"),base/"a"/(run+".pt"))
            a,m=trial(base/"a",12000,True)
            b,n=trial(base/"b",12000)
            self.assertEqual((a.actions,a.total_lost,a.updates),(b.actions,b.total_lost,b.updates))
            self.assertEqual(m["games"],n["games"])
            self.assertEqual(m["prefixes"],n["prefixes"])
            for x,y in [(a.history,b.history),(a.lost,b.lost),(m["obs"],n["obs"]),*zip(a.buffer.data,b.buffer.data)]:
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

    def test_old_and_follow(self):
        g=read(FIXED)
        from phase213 import OLD
        old=next(x for x in read(OLD/"M1-S1/games.json") if x["clears"] and x["kind"]=="S")
        x=play(("R0-S1","formal",old["step"],"S",old["seed"]))
        y=play(("R0-S1","follow",old["step"],"L",old["seed"]))
        confirm(x,y)
        self.assertTrue(all(x[k]==v for k,v in old.items() if k!="run"))
        self.assertLess(frames(y)["mc_error"],1e-8)
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"copy.json"
            row=dict(seed=g["seed"],score=1110,kills=66,seconds=7913/60,actions=g["actions"],reward="R2",life_penalty=50)
            save_trace(f,row,"R2-50-S1")
            v=Playback(f)
            v.seek(7913)
            self.assertEqual((v.score,v.penalty),(1110,150))
            v.seek(7785)
            self.assertEqual(v.penalty,100)
            bad=read(f)
            bad["config"]["life_penalty"]=25
            save(f,bad)
            with self.assertRaises(ValueError):
                replay(f)


if __name__=="__main__":
    unittest.main()
