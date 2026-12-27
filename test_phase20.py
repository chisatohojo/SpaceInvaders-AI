import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from phase1.episodes import replay
from phase20.agent import Agent, Buffer, epsilon, successors, targets
from phase20.common import Progress, read
from phase20.evaluate import episode, save_trace, summary, weights, qvalues
from phase20.train import train, snapshot, load_checkpoint
from phase20.workers import vector


class LearningTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA build and GPU")
    def test_cuda_update_and_checkpoint(self):
        with TemporaryDirectory() as tmp:
            from phase20.train import checkpoint
            a=Agent(41,True,"cuda")
            a.buffer.total=10000
            s=np.ones((16,128),dtype=np.float32)
            y=np.zeros(16,dtype=int)
            a.learn(s,y,y,s,y)
            self.assertTrue(next(a.online.parameters()).is_cuda)
            self.assertEqual(a.updates,4)
            file=Path(tmp)/"cuda.pt"
            checkpoint(a,{},file)
            b=Agent(41,True,"cuda")
            load_checkpoint(b,file)
            self.assertEqual(b.updates,4)
            self.assertEqual(a.act(s).tolist(),b.act(s).tolist())
            self.assertEqual(a.update(),b.update())

    def test_targets(self):
        r=torch.tensor([1.,2.])
        terminal=torch.tensor([0.,1.])
        target=torch.tensor([[5.,2.],[1.,4.]])
        online=torch.tensor([[3.,6.],[5.,1.]])
        torch.testing.assert_close(targets(r,terminal,target),torch.tensor([5.95,2.]))
        torch.testing.assert_close(targets(r,terminal,target,online),torch.tensor([2.98,2.]))

    def test_buffer_and_eps(self):
        b=Buffer(3)
        for i in (1,3):
            a=np.arange(i,i+2)
            s=np.tile(a[:,None],(1,128))/255
            b.append(s,a,a,s,a>3)
        self.assertEqual(b.total,4)
        self.assertEqual(b.data[0][:,0].tolist(),[4,2,3])
        self.assertEqual(b.data[4].tolist(),[1,0,0])
        for i,e in [(0,1.),(250000,.525),(500000,.05),(800000,.05)]:
            self.assertAlmostEqual(epsilon(i),e)

    def test_sync_and_parallel_updates(self):
        a=Agent(123,False)
        a.buffer.total=9984
        x=np.zeros((16,128))
        y=np.ones(16,dtype=int)
        with torch.no_grad():
            a.online[0].bias.add_(1)
        self.assertFalse(torch.equal(a.online[0].bias,a.target[0].bias))
        a.learn(x,y,y,x,y)
        self.assertTrue(torch.equal(a.online[0].bias,a.target[0].bias))
        a.learn(x,y,y,x,y)
        self.assertEqual((a.buffer.total,a.updates),(10016,4))

    def test_final_obs(self):
        after=np.array([[7],[8],[9]])
        end=np.array([True,False,False])
        cut=np.array([False,True,False])
        result=successors(after,end,cut,dict(final_obs=[[1],[2],None],_final_obs=end|cut))
        self.assertEqual(result.tolist(),[[1],[2],[9]])
        self.assertEqual(after.tolist(),[[7],[8],[9]])

    def test_worker_reset(self):
        e=vector([19001000],[[]])
        try:
            e.reset()
            for _ in range(1500):
                obs,_,term,trunc,info=e.step([1])
                if term[0]:
                    self.assertEqual(info["final_info"]["seed"][0],19001000)
                    self.assertFalse(np.array_equal(successors(obs,term,trunc,info),obs))
                    self.assertEqual(e.get_attr("episode_seed")[0],19001001)
                    return
            self.fail("no game over")
        finally:
            e.close()

    def test_resume_monitor_and_replay(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            progress=Progress(path/"progress.json")
            progress.write(force=True,run="D1-S1")
            args=("D1-trial",19000000,4,progress)
            opt=dict(root=path,work=path)
            train(*args,stop=10016,**opt)
            for i in range(2):
                subprocess.run([sys.executable,"-m","phase20.monitor","--status",str(progress.path),
                                "--seconds","0.3","--shot",str(path/"monitor.png")],check=True,timeout=15)
                self.assertTrue((path/"monitor.png").exists())
            train(*args,stop=10032,resume=True,**opt)
            a=Agent(19000000,True)
            meta=load_checkpoint(a,path/"D1-trial.pt")
            self.assertEqual(a.updates,8)
            self.assertEqual(read(progress.path)["step"],10032)
            train(*args,stop=10032,**opt)
            b=Agent(19000000,True)
            ref=load_checkpoint(b,path/"D1-trial.pt")
            self.assertEqual(meta["games"],ref["games"])
            np.testing.assert_array_equal(meta["obs"],ref["obs"])
            for x,y in zip(a.online.parameters(),b.online.parameters()):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
            model=path/"model.npz"
            snapshot(a,model)
            obs=meta["obs"][0]
            np.testing.assert_allclose(qvalues(weights(model),obs),
                a.online(torch.from_numpy(obs)).detach().numpy(),atol=1e-5)
            game=episode((model,10032,"V",20000000))
            self.assertEqual(summary([game])["mean_score"],game["score"])
            trace=path/"replay.json"
            save_trace(trace,game,"test",model)
            self.assertEqual(replay(trace)["score"],game["score"])
