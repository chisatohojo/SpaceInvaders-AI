import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from phase1.env import Invaders,shape_reward
from phase1.settings import Config
from phase20.agent import Agent, Buffer, targets
from phase20.common import Progress, REWARD_RUNS, read
from phase20.workers import vector
from phase20.evaluate import reward_of,episode,save_trace
from phase20.train import train,load_checkpoint,snapshot
from phase22.td import Window


class Rewards(unittest.TestCase):
    def test_posthoc_and_independent_ranges(self):
        from phase22.post import archived, verify, INDEPENDENT
        from phase1.settings import SEEDS
        for k in "SL":
            self.assertEqual(len(INDEPENDENT[k]),len(SEEDS[k]))
            for seeds in SEEDS.values():
                self.assertTrue(set(INDEPENDENT[k]).isdisjoint(seeds))
        self.assertTrue(set(INDEPENDENT["S"]).isdisjoint(INDEPENDENT["L"]))
        for run in ("D1-S1","B1"):
            g=verify(next(archived(run)))
            self.assertEqual(g["score"],g["kill_points"]+g["other_points"])
            self.assertEqual(sum(g["points"].values()),g["events"])
            self.assertLess(g.get("mc_error",0),1e-9)

    def test_scale_and_target(self):
        for key,expected in [("R0",[0,80,-5]),("R1",[0,1,-1]),("R2",[-50,30,-55]),("R3",[0,5,-5/16])]:
            rewards=[shape_reward(Config(reward=key),v,1) for v in (0,80,-5)]
            self.assertEqual(rewards,expected)
            b=Buffer(3)
            s=np.zeros((3,128))
            b.append(s,[0]*3,rewards,s,[False]*3)
            np.testing.assert_array_equal(b.data[2],expected)
            v=targets(torch.tensor(rewards),torch.tensor([0.,1.,0.]),
                      torch.tensor([[2.,4.]]*3),torch.tensor([[6.,1.]]*3))
            np.testing.assert_allclose(v.numpy(),np.array(expected)+[1.98,0,1.98],rtol=1e-6)

    def test_vector_rewards(self):
        for key in ("R1","R3"):
            v=vector([19001000,19001001],[[],[]],reward=key)
            env=Invaders()
            try:
                env.reset(seed=19001000)
                v.reset()
                total=0
                while not env.done:
                    _,raw,*_=env.step(1)
                    _,r,t,_,info=v.step([1,1])
                    self.assertEqual(r[0],np.sign(raw) if key=="R1" else raw/16)
                    total+=r[0]
                self.assertTrue(t[0])
                self.assertGreater(total,0)
                self.assertEqual(info["final_info"]["score"][0],env.score)
                self.assertEqual(info["final_info"]["reward_sum"][0],total)
            finally:
                env.close()
                v.close()

    def test_evaluation(self):
        with TemporaryDirectory() as folder:
            rows=[]
            for key in ("R0","R1","R3"):
                path=Path(folder)/(key+".npz")
                a=Agent(1234,True,reward=key)
                with torch.no_grad():
                    a.online[-1].bias[1]=10
                snapshot(a,path)
                self.assertEqual(reward_of(path),key)
                row=episode((path,0,"S",19001002,key))
                with self.assertRaises(ValueError):
                    episode((path,0,"S",19001002,"R2"))
                trace=path.with_suffix(".json")
                save_trace(trace,row,"test",path)
                data=read(trace)
                self.assertEqual(data["config"]["reward"],key)
                delta=np.diff([0]+data["scores"])
                rewards={"R0":delta,"R1":np.sign(delta),"R3":delta/16}[key]
                self.assertEqual(row["reward_sum"],sum(rewards))
                self.assertAlmostEqual(row["mc"],sum(v*(1-.99**(i+1))/.01
                                            for i,v in enumerate(rewards))/len(rewards))
                rows.append(row)
            self.assertEqual(len({r["score"] for r in rows}),1)
            self.assertEqual(len({r["moves"] for r in rows}),1)
            self.assertAlmostEqual(rows[2]["mc"]*16,rows[0]["mc"])

    def test_td(self):
        window=Window()
        window.add(torch.zeros(32),torch.tensor([2.,-1.,0.,1.]*8),
                   torch.tensor([1.,0.,0.,0.]*8),11.,.625)
        r=window.flush(20000)
        self.assertEqual(r["scored"]["linear_rate"],1.)
        self.assertEqual(r["zero"]["linear_rate"],0.)
        self.assertEqual(r["all"]["mae"],1.)
        self.assertEqual(r["all"]["negative"],.25)
        self.assertEqual(r["all"]["p95"],2.)
        self.assertEqual(r["clip_rate"],1.)

    def test_resume_and_monitor(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            p=Progress(root/"progress.json",work=root)
            name="D1-R3-S1"
            p.write(force=True,phase="2.2",reward="R3",run=name,states=dict.fromkeys(REWARD_RUNS,"test"))
            args=(name,19001003,16,p)
            kw=dict(root=root,work=root,reward="R3")
            train(*args,stop=10032,**kw)
            path=root/(name+".pt")
            with self.assertRaises(ValueError):
                load_checkpoint(Agent(0,True,reward="R1"),path)
            for _ in range(2):
                subprocess.run([sys.executable,"-m","phase20.monitor","--seconds",".3","--status",str(p.path),
                                "--shot",str(root/"monitor.png")],check=True,timeout=20)
            self.assertTrue((root/"monitor.png").is_file())
            train(*args,stop=20000,resume=True,**kw)
            first=Agent(0,True,reward="R3")
            m=load_checkpoint(first,path)
            train(*args,stop=20000,**kw)
            second=Agent(0,True,reward="R3")
            n=load_checkpoint(second,path)
            self.assertEqual(m["td"],n["td"])
            self.assertEqual(m["td"][0]["all"]["n"],80000)
            self.assertEqual(m["games"],n["games"])
            for x,y in zip(first.online.parameters(),second.online.parameters()):
                torch.testing.assert_close(x,y,atol=0,rtol=0)
