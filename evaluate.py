"""Select on validation only. Both comparison policies hold FIRE as well."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from agent import play

def measure(pool, model, seeds):
    rows = pool.starmap(play, [(model, seed, 1700) for seed in seeds], chunksize=1)
    return dict(clears=sum(r['clear'] for r in rows),
                mean_score=float(np.mean([r['score'] for r in rows])),
                mean_kills=float(np.mean([r['kills'] for r in rows])),
                rows=rows)

def save(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')

def evaluate(args):
    dst=Path(args.out)
    dst.mkdir(exist_ok=False,parents=True)
    with Pool(args.workers) as pool:
        if args.run:
            folder=Path(args.run)
            results={}
            for gen in args.gens:
                w=np.load(folder/f'g{gen:03}.npy')
                res=measure(pool,w,range(1000100,1000112))
                results[gen]=res
                print('validation',gen,res['clears'],res['mean_score'],res['mean_kills'],flush=True)
            best=max(results,key=lambda g:(results[g]['clears'],results[g]['mean_kills'],results[g]['mean_score']))
            save(dst/'validation.json',dict(selected=best,results=results))
            w=np.load(folder/f'g{best:03}.npy')
        else:
            w=np.load(args.model)
        np.save(dst/'policy.npy',w)
        report={}
        for name, model in [('NN',w),('random','random'),('stationary','stationary')]:
            res=measure(pool,model,range(2000100,2000100+args.count))
            report[name]=res
            print(name,res['clears'],res['mean_score'],res['mean_kills'],flush=True)
            save(dst/'test.json',report)
        best_episode=max(report['NN']['rows'],key=lambda r:(r['clear'],r['lives'] if r['clear'] else r['kills'],-r['steps']))
        demo=play(w,best_episode['seed'],1700,trace=True)
        assert best_episode=={k:v for k,v in demo.items() if k!='actions'}
        save(dst/'demo.json',demo)
        print('Demo',best_episode)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run')
    p.add_argument('--model',default='results/policy.npy')
    p.add_argument('--gens',type=int,nargs='+',default=[2,5,10,15,20,24,28,31])
    p.add_argument('--count',type=int,default=32)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--out',default='evaluation')
    evaluate(p.parse_args())
