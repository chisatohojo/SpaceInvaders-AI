from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest

import numpy as np
import torch

from phase20.common import Progress,read
from phase20.evaluate import check_schedule,episode,temporal_of
from phase20.train import checkpoint,load_checkpoint,snapshot,train
from phase25.gui import launch
from phase26 import rate,SCHEDULES,folder,RUNS
from phase26.learner import ScheduledAgent


class ScheduleTests(unittest.TestCase):
    def test_schedule(self):
        for step in [0,10000,499984,500000,500016,750000,1000000]:
            self.assertEqual(rate(SCHEDULES["LR0"],step),.0001)
            self.assertEqual(rate(SCHEDULES["LR1"],step),.00005)
            if step<=500000:
                self.assertEqual(rate(SCHEDULES["LR2"],step),.0001)
        self.assertLess(rate(SCHEDULES["LR2"],500016),.0001)
        self.assertAlmostEqual(rate(SCHEDULES["LR2"],750000),.000055)
        self.assertEqual(rate(SCHEDULES["LR2"],1000000),.00001)
        self.assertEqual(rate(SCHEDULES["LR2"],1100000),.00001)

    def test_late_resume(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"resume.pt"
            a=ScheduledAgent(4,16,"LR2")
            s=np.zeros((16,512),dtype=np.float32)
            s[:,1]=1
            a.history=s
            # Synthetic clock near the middle of the decay. Give Adam a real first moment.
            a.decisions=a.buffer.total=750000
            a.actions=bytearray(a.steps)
            a.set_rate()
            opt=a.optimizer
            def vector_update(agent):
                agent.observe(np.zeros(16,int),np.ones(16),s[:,-128:],s[:,-128:],
                              np.zeros(16,bool),np.zeros(16,bool))
            vector_update(a)
            self.assertIs(opt,a.optimizer)
            self.assertNotEqual(a.steps,a.buffer.total)
            self.assertEqual(a.lr,rate(SCHEDULES["LR2"],750016))
            checkpoint(a,{},path)
            with self.assertRaises(ValueError):
                load_checkpoint(ScheduledAgent(4,16,"LR1"),path)
            b=ScheduledAgent(4,16,"LR2")
            load_checkpoint(b,path)
            self.assertEqual(b.lr,a.lr)
            for x,y in zip(a.online.parameters(),b.online.parameters()):
                for key in ("step","exp_avg","exp_avg_sq"):
                    torch.testing.assert_close(a.optimizer.state[x][key],b.optimizer.state[y][key],atol=0,rtol=0)
            vector_update(a)
            vector_update(b)
            for x,y in zip(a.online.parameters(),b.online.parameters()):
                torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_prefix_and_model(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            run="T1-N1-LR2-S1"
            ref=folder("T1-N1-LR0-S1")
            p=Progress(root/"status.json",work=root)
            args=(run,11000000,16,p)
            kw=dict(root=root,work=root,loss_id="L0",gamma=.99,temporal=(4,3),lr_id="LR2")
            train(*args,stop=10032,**kw)
            train(*args,stop=20000,resume=True,**kw)
            self.assertEqual(read(root/run/"td.json"),read(ref/"td.json")[:1])
            self.assertEqual(len(read(root/run/"updates.json")),10)
            path=root/run/"0010000.npz"
            check_schedule(path,"LR2",10000)
            with self.assertRaises(ValueError):
                check_schedule(path,"LR1",10000)
            self.assertEqual(temporal_of(ref/path.name),(4,3))
            self.assertEqual(episode((path,10000,"V",20000000)),episode((ref/path.name,10000,"V",20000000)))

    def test_gui(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=Progress(root/"status.json",work=root)
            p.write(force=True,phase="2.6",states=dict.fromkeys(RUNS,"test"),run="T1-N1-LR2-S1",
                    lr_id="LR2",lr=.000055,seed=11000000)
            self.assertEqual(launch("--status",p.path,"--seconds",.3,"--shot",root/"gui.png").wait(15),0)
            self.assertTrue((root/"gui.png").exists())
