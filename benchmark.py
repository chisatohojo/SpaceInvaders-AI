"""Evaluate both controllers on the same unseen seeds. Each wave has a time cap."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from agent import game, Policy
from pilot import Pilot

MODEL = 'flight/epoch60.npz'
LIMIT = 1700


def play(seed, model=MODEL, waves=3, trace=False):
    env = game(seed)
    net = Pilot(model) if model.endswith('.npz') else Policy(np.load(model))
    score, previous, start = 0, 36, 0
    cleared, actions = [], []
    for step in range(1, LIMIT*waves+1):
        move = net.act(env.getRAM().tolist())
        if trace:
            actions.append(move)
        score += int(env.act(move))
        remain = int(env.getRAM()[17])
        if previous and remain == 0:
            start = step
            cleared.append(dict(step=step, score=score, lives=env.lives()))
            if len(cleared) == waves:
                break
        previous = remain
        if env.game_over() or step-start >= LIMIT:
            break
    row = dict(seed=seed, score=score, steps=step, lives=env.lives(),
               kills=36*len(cleared)+(36-remain if remain else 0),
               clears=len(cleared), milestones=cleared, game_over=env.game_over())
    if trace:
        row['actions'] = actions
    return row


def main(args):
    out = Path(args.out)
    out.mkdir(exist_ok=False, parents=True)
    if args.waves < 1 or args.count < 1:
        raise ValueError('Positive waves and count required')
    with Pool(args.workers) as pool:
        for name, model, waves in [('original','results/policy.npy',1),
                                   ('pilot',args.model,args.waves)]:
            rows = pool.starmap(play, [(seed,model,waves) for seed in
                                       range(args.first,args.first+args.count)], chunksize=1)
            summary = dict(model=model, games=len(rows), waves=waves,
                           completed=[sum(r['clears']>=i for r in rows) for i in range(1,waves+1)],
                           mean_score=float(np.mean([r['score'] for r in rows])),
                           mean_kills=float(np.mean([r['kills'] for r in rows])))
            print(name,summary,flush=True)
            (out/f'{name}.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
    best = max(rows, key=lambda r:(r['clears'], r['kills'], r['lives'], -r['steps']))
    example = play(best['seed'], args.model, args.waves, True)
    assert best == {k:v for k,v in example.items() if k!='actions'}
    print('Demo', best)
    (out/'showcase.json').write_text(json.dumps(example,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--out', default='new_eval')
    for key, val in dict(first=5100000, count=64, waves=3, workers=8).items():
        parser.add_argument('--'+key, type=int, default=val)
    main(parser.parse_args())
