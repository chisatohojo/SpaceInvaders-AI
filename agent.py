"""Reactive policy for the existing Atari 2600 Space Invaders environment."""
import ale_py as ap
import numpy as np

H = 8
N = H * 9
ACTIONS = (12, 1, 11)  # ALE codes for left+fire, fire, right+fire
COLUMNS = [[16 * j for j in range(6) if mask & (1 << j)] or [40] for mask in range(64)]

def game(seed, sticky=0.25, skip=4):
    ap.ALEInterface.setLoggerMode(ap.LoggerMode.Error)
    a = ap.ALEInterface()
    a.setInt("random_seed", int(seed))
    a.setInt("frame_skip", skip)
    a.setFloat("repeat_action_probability", float(sticky))
    a.loadROM(ap.roms.get_rom_path("space_invaders"))
    return a

def features(r, last):
    x = r[28]
    mask = (r[18] | r[19] | r[20] | r[21] | r[22] | r[23]) & 63
    cols = COLUMNS[mask]
    dx = r[26] - x
    near = min((dx + col for col in cols),key=abs)
    center = dx + sum(cols)/len(cols)
    # Local horizontal position and proximity of approaching projectiles
    danger = offset = 0.
    for j in (81,82):
        y = r[j]
        d = r[j+2] - 4 - x
        if 58 < y <= 96 and abs(d) < 22:
            weight = min(1., (y-58)/19) * (1 - abs(d)/22.)
            danger += weight
            offset += weight * d/8.
    return (near/9., center/32., (x-78)/68., danger*2., offset*2., last, (r[17]-18)/36., 1.)

class Policy:
    def __init__(self, weights):
        w = np.asarray(weights, dtype=np.float64).reshape(H,9)
        self.hidden = w[:,:8].copy()
        self.out = w[:,8].copy()
        self.last = 0

    def act(self, ram):
        h = np.tanh(self.hidden @ features(ram, self.last))
        self.h = h
        z = self.out @ h
        self.last = 1 if z > .22 else -1 if z < -.22 else 0
        return ACTIONS[self.last+1]

def play(weights, seed, limit=2200, sticky=.25, trace=False):
    a = game(seed,sticky)
    policy = Policy(weights) if not isinstance(weights,str) else None
    rng = np.random.default_rng(seed)
    score = 0
    actions = []
    start = a.getEpisodeFrameNumber()
    r=a.getRAM().tolist()
    remaining = 36
    clear_step = None
    for t in range(1, limit+1):
        if policy is not None:
            move = policy.act(r)
        elif weights == 'random':
            move = ACTIONS[rng.integers(3)]
        elif weights == 'stationary':
            move = 1
        else:
            raise ValueError(weights)
        if trace:
            actions.append(move)
        score += int(a.act(move))
        r = a.getRAM().tolist()
        if r[17] == 0 or (remaining <= 1 and r[17] == 36):
            remaining = 0
            clear_step = t
            break
        remaining = min(remaining, r[17])
        if a.game_over():
            break
    result = dict(seed=int(seed),score=score,kills=36-remaining,lives=a.lives(),steps=t,
                  frames=a.getEpisodeFrameNumber()-start,clear=clear_step is not None,
                  game_over=a.game_over())
    if trace:
        result['actions']=actions
    return result
