from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import os
import sys
import subprocess
import numpy as np
import torch

from phase20.common import STEPS,read,save,Progress
from phase20.train import train
from phase27 import Extension,OLD_WORK,BASE,LIMIT,EXTRA,RUNS,CONFIG,MARKS,INDEPENDENT
from phase27.progress import low,commit_free


class LongTests(unittest.TestCase):
    def test_extension_auc(self):
        from phase27.analysis import stability
        rows=[dict(run=r,kind="V",step=s,mean_score=s/BASE) for r in (*RUNS,"all") for s in MARKS]
        result=stability(rows)[0]
        self.assertEqual(result["extension_auc"],3.)
        self.assertEqual(result["normalized_auc"],2.5)

    def test_protocol(self):
        self.assertEqual(STEPS,1000000)
        self.assertEqual(LIMIT,5000000)
        self.assertEqual(len(RUNS)*EXTRA,12000000)
        self.assertEqual(len(MARKS),53)
        self.assertEqual(CONFIG["lr"]["initial"],.00005)
        self.assertFalse(set(INDEPENDENT["S"])&set(INDEPENDENT["L"]))
        fields=dict(speed=1000,step=2000000,run_elapsed=1050)
        Extension().timing(fields,dict(source_elapsed=40,baseline_elapsed=50,games=[dict(clears=2)]),LIMIT)
        self.assertEqual(fields["total"],5000000)
        self.assertEqual(fields["eta"],7020)
        self.assertEqual(fields["run_elapsed"],1000)
        self.assertEqual(fields["clear2"],1)

    def test_reserves(self):
        if os.name=="nt":
            self.assertGreater(commit_free(),0)
        s=dict(available=1500,disk=20,commit=3000)
        self.assertFalse(low(s))
        for k in s:
            self.assertTrue(low(dict(s,**{k:0})))

    @unittest.skipUnless((OLD_WORK/"T1-N1-LR1-S1.pt").exists(),"Private 98% restart file")
    def test_continuous_vs_resume(self):
        run=next(iter(RUNS))
        ex=Extension()
        ex.source=lambda r:OLD_WORK/(r+".pt")
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            def advance(tag,end):
                w=root/tag
                p=Progress(w/"progress.json",work=w)
                p.pause=False
                train(run,RUNS[run],16,p,stop=end,work=w,root=w,resume=True,loss_id="L0",
                      gamma=.99,temporal=(4,3),lr_id="LR1",extension=ex)
            advance("a",980128)
            advance("b",980048)
            advance("b",980128)
            def state(tag):
                return torch.load(root/tag/(run+".pt"),map_location="cpu",weights_only=False)
            a,b=state("a"),state("b")
            self.assertEqual(a["meta"]["prefixes"],b["meta"]["prefixes"])
            self.assertEqual(a["meta"]["games"],b["meta"]["games"])
            x,y=a["agent"],b["agent"]
            self.assertEqual(x["actions"],y["actions"])
            self.assertEqual(x["actions"],(OLD_WORK/run/"train.actions").read_bytes()[:980128])
            for k in ("online","target"):
                for name,v in x[k].items():
                    self.assertTrue(torch.equal(v,y[k][name]))
            self.assertEqual(x["rng"],y["rng"])
            self.assertTrue(np.array_equal(x["history"],y["history"]))
            for u,v in zip(x["buffer"].data,y["buffer"].data):
                self.assertTrue(np.array_equal(u,v))
            for i,st in x["optimizer"]["state"].items():
                for key,t in st.items():
                    self.assertTrue(torch.equal(t,y["optimizer"]["state"][i][key]))

    def test_hidden_gui(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            save(d/"s.json",dict(phase="2.7",step=2300000,total=1300000,states=dict.fromkeys(RUNS,"test")))
            for i in range(2):
                subprocess.run([sys.executable,"-m","phase20.monitor","--status",str(d/"s.json"),
                  "--shot",str(d/f"{i}.png"),"--seconds","0.15"],check=True,
                  env=dict(os.environ,SDL_VIDEODRIVER="dummy"))
                self.assertTrue((d/f"{i}.png").exists())
