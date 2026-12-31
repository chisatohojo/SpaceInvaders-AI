"""Sampling preflight. All buffers are synthetic and have no environment steps."""
from math import floor,sqrt
from time import perf_counter
import numpy as np
from phase20.common import save
from .replay import Ring,goal
from . import WORK


def fixture(late,m,n=10000):
    b=Ring(19,m,n)
    x=np.zeros((n,512),np.float32)
    x[:late,17-128]=3/255
    b.later=np.zeros(n,bool)
    b.append(x,[0]*n,[0]*n,x,[False]*n,[3]*n)
    b.validate()
    return b


def simulate(batches=50000):
    rows=[]
    for m in (1,2,4):
        for late in (0,1,10,50,100,200,250,500,1000,2000,5000,10000):
            if m==1 and late not in (1,100,500,1000,5000):
                continue
            n=10000
            b=fixture(late,m,n)
            counts=np.zeros(n,np.int64)
            slots=np.zeros(32,np.int64)
            for _ in range(batches):
                i=b.draw()
                assert len(i)==32 and min(i)>=0 and max(i)<n
                if late<1000 and b.has_late:
                    a=i[i<late].tolist()
                    assert len(set(a))==len(a)
                np.add.at(counts,i,1)
                slots+=i<late
            def uniform(arr):
                if len(arr)<2 or not arr.sum():
                    return None
                z=float(((arr-arr.mean())**2/arr.mean()).sum()/(len(arr)-1))
                assert z<1+9*sqrt(2/(len(arr)-1)),z
                return z
            r=late/n
            p=goal(r,m)
            x=p*32
            natural=r==0 or r>=.10
            no=(1-r)**32 if natural else max(0,1-x)
            measured=counts[:late].sum()/(batches*32)
            assert abs(measured-p)<7*sqrt(p*(1-p)/(32*batches))+1e-10
            assert abs(b.zero/batches-no)<7*sqrt(no*(1-no)/batches)+1e-10
            if not natural:
                assert b.quota_hist[floor(x):floor(x)+2].sum()==batches
            rows.append(dict(multiplier=m,stock=r,goal=p,observed=float(measured),batches=batches,
                expected=x,avg=float(measured*32),zero_expected=no,zero=b.zero/batches,
                chi_late=uniform(counts[:late]),chi_normal=uniform(counts[late:]),hist=b.quota_hist.tolist(),
                position_counts=slots.tolist()))
    return rows


def micro():
    rows=[]
    for m in (2,4):
        for n in (1000,2000,5000):
            b=fixture(n,m,100000)
            rng=np.random.default_rng(212)
            for _ in range(500):
                b.batch(rng)
            before=b.draw_ns
            t=perf_counter()
            for _ in range(10000):
                b.batch(rng)
            elapsed=perf_counter()-t
            b.validate()
            rows.append(dict(multiplier=m,capacity=100000,stock=n/100000,batches=10000,
                draw_us=(b.draw_ns-before)/1e7,batch_us=elapsed*100,batches_s=10000/elapsed))
    return rows


if __name__=="__main__":
    save(WORK/"sampling_test.json",simulate())
    save(WORK/"micro.json",micro())
