"""Online telemetry for CPU training. One bounded window, no sample logs."""
import numpy as np

EDGES=[0,.01,.05,.1,.25,.5,.75,1,1.5,2,4,8,16,32,64,128]


def describe(q,y,loss_id=None):
    from phase20.common import LOSSES
    beta=LOSSES[loss_id or "L0"]["beta"]
    td=y.astype(np.float64)-q
    a=np.abs(td)
    if not len(td):
        return dict(n=0)
    median,p95,p99=np.percentile(a,[50,95,99])
    if beta is None:
        loss=a*a
        derivative=2*a
    else:
        loss=np.where(a<beta,.5*a*a/beta,a-.5*beta)
        derivative=np.minimum(1.,a/beta)
    return dict(n=len(td),td=float(td.mean()),mae=float(a.mean()),median=float(median),
                p95=float(p95),p99=float(p99),maximum=float(a.max()),linear=int((a>beta).sum()) if beta else None,
                linear_rate=float((a>beta).mean()) if beta else None,positive=float((td>0).mean()),
                above1=int((a>1).sum()),above16=int((a>16).sum()),
                rate1=float((a>1).mean()),rate16=float((a>16).mean()),
                derivative=float(derivative.mean()),batch_derivative=float(derivative.mean()/32),
                derivative_histogram=np.histogram(derivative,bins=EDGES+[np.inf])[0].tolist(),
                negative=float((td<0).mean()),q=float(q.mean(dtype=np.float64)),
                target=float(y.mean(dtype=np.float64)),
                loss=float(loss.mean()),
                histogram=np.histogram(a,bins=EDGES+[np.inf])[0].tolist())


class Window:
    def __init__(self,loss_id=None):
        self.loss_id=loss_id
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
        from phase20.common import LOSSES
        lid=getattr(self,"loss_id",None)
        q,y,r=self.samples[:self.size].transpose(1,0,2).reshape(3,-1)
        norm,loss=self.batches[:self.size].T
        scored=r!=0
        result=dict(step=step,updates=self.size,grad_norm=float(norm.mean(dtype=np.float64)),
                    grad_max=float(norm.max()),clipped=int((norm>10).sum()),
                    clip_rate=float((norm>10).mean()),loss=float(loss.mean(dtype=np.float64)),
                    all=describe(q,y,lid),scored=describe(q[scored],y[scored],lid),
                    zero=describe(q[~scored],y[~scored],lid))
        if lid:
            regular=(r>=5)&(r<=30)
            result.update(loss_id=lid,loss_name=LOSSES[lid]["loss"],beta=LOSSES[lid]["beta"],
                          batch_loss_max=float(loss.max()),q_abs_max=float(abs(q).max()))
            for k,mask in (("regular",regular),("bonus",r==200),("other",scored & ~regular & (r!=200))):
                result[k]=describe(q[mask],y[mask],lid)
        self.size=0
        return result
