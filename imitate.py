"""Collect demonstrations in ALE and fit a 4-16-3 MLP using Adam in NumPy."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from agent import ACTIONS, game
from pilot import observe


def teacher(obs):
    d, *risk = obs
    desired = 2 if d > .5 else 0 if d < -.5 else 1
    return min((desired, 1, 0, 2), key=lambda k: 10*risk[k]+abs(k-desired))


def sample(seed):
    env = game(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(2400):
        features = observe(env.getRAM().tolist())
        label = teacher(features)
        rows.append((*features, label))
        # Visit states after an occasional off-policy move, retaining teacher labels.
        move = int(rng.integers(3)) if rng.random() < .04 else label
        env.act(ACTIONS[move])
        if env.game_over():
            break
    return np.array(rows, dtype=np.float64)


def train(args):
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    with Pool(args.workers) as pool:
        samples = pool.map(sample, range(args.seed, args.seed+args.games), chunksize=1)
    data = np.concatenate(samples)
    report = dict(args=vars(args), samples=list(map(len, samples)), history=[])
    print('Training decisions:', len(data), flush=True)
    w, b = rng.normal(0, .4, (4,16)), np.zeros(16)
    v, c = rng.normal(0, .3, (16,3)), np.zeros(3)
    params = [w,b,v,c]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(args.epochs):
        rng.shuffle(data, axis=0)
        correct = 0
        for start in range(0, len(data), 256):
            batch = data[start:start+256]
            x, y = batch[:,:4], batch[:,4].astype(int)
            h = np.tanh(x @ w + b)
            z = h @ v + c
            correct += int(np.sum(z.argmax(axis=1)==y))
            dz = np.exp(z-z.max(axis=1,keepdims=True))
            dz /= dz.sum(axis=1,keepdims=True)
            dz[np.arange(len(x)),y] -= 1
            dz /= len(x)
            dh = (dz @ v.T)*(1-h*h)
            grads = [x.T @ dh, dh.sum(axis=0), h.T @ dz, dz.sum(axis=0)]
            t += 1
            for i, (param, grad) in enumerate(zip(params, grads)):
                first[i] = .9*first[i] + .1*grad
                second[i] = .999*second[i] + .001*grad**2
                param -= .012 * (first[i]/(1-.9**t)) / (np.sqrt(second[i]/(1-.999**t))+1e-8)
        report['history'].append(dict(epoch=epoch+1, online_accuracy=correct/len(data)))
        if (epoch+1)%10 == 0 or epoch+1 == args.epochs:
            print(epoch+1, correct/len(data), flush=True)
            np.savez(folder/f'epoch{epoch+1}.npz', w=w,b=b,v=v,c=c)
    (folder/'training.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',default='new_run')
    for key,value in dict(seed=41000, games=32, workers=8, epochs=60).items():
        parser.add_argument('--'+key, type=int, default=value)
    train(parser.parse_args())
