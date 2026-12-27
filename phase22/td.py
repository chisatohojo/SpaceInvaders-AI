"""Online telemetry for CPU training. One bounded window, no sample logs."""
import numpy as np

EDGES=[0,.01,.05,.1,.25,.5,.75,1,1.5,2,4,8,16,32,64,128]


def describe(q,y):
    td=y.astype(np.float64)-q
    a=np.abs(td)
    if not len(td):
        return dict(n=0)
    median,p95=np.percentile(a,[50,95])
    return dict(n=len(td),td=float(td.mean()),mae=float(a.mean()),median=float(median),
                p95=float(p95),maximum=float(a.max()),linear=int((a>1).sum()),
                linear_rate=float((a>1).mean()),positive=float((td>0).mean()),
                negative=float((td<0).mean()),q=float(q.mean(dtype=np.float64)),
                target=float(y.mean(dtype=np.float64)),
                loss=float(np.where(a<1,.5*a*a,a-.5).mean()),
                histogram=np.histogram(a,bins=EDGES+[np.inf])[0].tolist())


class Window:
    def __init__(self):
        self.samples=np.zeros((2500,3,32),dtype=np.float32)
        self.batches=np.zeros((2500,2),dtype=np.float32)
        self.size=0

    def add(self,pred,target,rewards,norm,loss):
        i=self.size
        self.samples[i,0]=pred.detach().numpy()
        self.samples[i,1]=target.numpy()
        self.samples[i,2]=rewards.numpy()
        self.batches[i]=norm,loss
        self.size+=1

    def flush(self,step):
        q,y,r=self.samples[:self.size].transpose(1,0,2).reshape(3,-1)
        norm,loss=self.batches[:self.size].T
        scored=r!=0
        result=dict(step=step,updates=self.size,grad_norm=float(norm.mean(dtype=np.float64)),
                    grad_max=float(norm.max()),clipped=int((norm>10).sum()),
                    clip_rate=float((norm>10).mean()),loss=float(loss.mean(dtype=np.float64)),
                    all=describe(q,y),scored=describe(q[scored],y[scored]),
                    zero=describe(q[~scored],y[~scored]))
        self.size=0
        return result
