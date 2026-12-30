"""Fixed synthetic replay, separate from ALE and formal accounting."""
import numpy as np
from phase20.common import save
from . import WORK
from .replay import Ring


def fixture(late,target,n=100):
    b=Ring(17,target,n)
    x=np.zeros((n,512),np.float32)
    x[:late,17-128]=3/255
    b.later=[False]*n
    b.append(x,[0]*n,[0]*n,x,[False]*n,[3]*n)
    return b


def simulate():
    out=[]
    for target in (.1,.2):
        for late in (0,1,2,8,int(100*target),99,100):
            b=fixture(late,target)
            steps=100000 if late==8 else 5000
            count=np.zeros(100,np.int64)
            duplicate=dups=0
            batches=np.zeros(33,int)
            order=np.zeros(32,int)
            for _ in range(steps):
                i=b.draw()
                assert len(i)==32 and min(i)>=0 and max(i)<100
                np.add.at(count,i,1)
                mask=i<late
                order+=mask
                tail=i[mask].tolist()
                batches[len(tail)]+=1
                duplicate+=32-len(set(i.tolist()))
                dups+=len(tail)-len(set(tail))
            def spread(v):
                return float(np.max(abs(v/v.mean()-1))) if len(v) else None
            rate=float(count[:late].sum()/(32*steps))
            if late==8:
                assert abs(rate-target)<.0004 and spread(count[:late])<.025 and spread(count[late:])<.04
                assert spread(order)<.04
            if late/100<target:
                assert not dups
            if late in (0,1,2):
                assert rate==late/32
            if late/100>=target:
                assert abs(rate-late/100)<.006
            out.append(dict(target=target,late=late,n=100,batches=steps,share=rate,ordinary_max_deviation=spread(count[late:]),
                 late_max_deviation=spread(count[:late]),position_deviation=spread(order) if late else None,
                 duplicate=duplicate/(32*steps),late_duplicate=dups,
                 counts=count.tolist(),slots=order.tolist(),batch_hist=batches.tolist()))
    return out


if __name__=="__main__":
    save(WORK/"sampling_test.json",simulate())
