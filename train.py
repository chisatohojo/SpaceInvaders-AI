"""Genetic search over all weights of a tiny MLP. Higher fitness is better."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from agent import N, play

def trial(job):
    w, seed, limit = job
    r=play(w,seed,limit)
    fitness=r['kills']+r['score']*.008+1.5*r['lives']+6*r['clear']-.0006*r['steps']
    return fitness,r

def train(args):
    rng=np.random.default_rng(args.seed)
    folder=Path(args.out)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'args.json').write_text(json.dumps(vars(args),indent=2))
    n=args.population
    pop=rng.normal(0,.6,(n,N))
    if args.parent:
        pop[0]=np.load(args.parent)
        pop[1:]=pop[0]+.3*pop[1:]
    start=time.monotonic()
    with Pool(args.workers) as pool, (folder/'history.jsonl').open('w') as log:
        for gen in range(args.generations):
            seeds=rng.integers(1,1000000,args.episodes)
            jobs=[(w,s,args.limit) for w in pop for s in seeds]
            runs=pool.map(trial,jobs,chunksize=1)
            fit=np.array([f for f,r in runs]).reshape(n,-1).mean(axis=1)
            best=fit.argsort()[::-1][:max(2,n//5)]
            elite=pop[best]
            rows=[r for f,r in runs]
            print(gen, round(time.monotonic()-start,1),'best/mean',round(fit.max(),2),round(fit.mean(),2),
                  'kills',max(r['kills'] for r in rows),'clears',sum(r['clear'] for r in rows),flush=True)
            np.save(folder/f'g{gen:03}.npy',elite[0])
            np.save(folder/'latest.npy',elite[0])
            log.write(json.dumps(dict(generation=gen,fitness=fit.tolist(),runs=rows))+'\n')
            log.flush()
            pop=elite[rng.integers(0,len(elite),size=n)].copy()
            pop+=rng.normal(size=pop.shape)*rng.choice([.03,.08,.15,.3],size=(n,1))
            pop[:len(elite)]=elite
            pop[-1]=rng.normal(0,.6,N)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(seed=42,population=32,generations=25,episodes=2,limit=1700,workers=6).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--out',default='run')
    p.add_argument('--parent')
    train(p.parse_args())
