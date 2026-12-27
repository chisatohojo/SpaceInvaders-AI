"""RAM-based features and a small imitation policy for an existing ALE game."""
import numpy as np
from agent import ACTIONS


def exposure(r):
    """Approximate how close each move comes to being unable to dodge in time."""
    x = r[28]
    threats = [(r[i+2]-4.5, r[i]) for i in (81, 82)
               if 72 <= r[i] <= 94 and abs(r[i+2]-4.5-x) < 25]
    if not threats:
        return (0., 0., 0.)
    risks = []
    for move in (-1, 0, 1):
        end = max(35, min(117, x + 2*move))
        penalty = 0.
        for bx, y in threats:
            reach = max(0, 86-y-2)
            margin = max(bx-max(35, end-reach), min(117, end+reach)-bx)
            penalty += max(0, 7.5-margin)**2
        risks.append(penalty)
    return risks


def aim(r):
    """Estimate a low, reachable target's horizontal offset at shot arrival."""
    x = r[28]
    direction = (r[24] & 2) - 1
    count = r[17]
    speed = (5 if count <= 1 else 2.2 if count <= 3 else
             1 if count <= 6 else .4 if count <= 21 else .13)
    rows = r[18:24]
    width = max(rows).bit_length()
    best, target = 1e6, 75
    for col in range(width):
        for row, mask in enumerate(rows):
            if not mask & (1 << col):
                continue
            steps = max(1, 7.25 + row*2.25 - r[16]*.25)
            if count <= 6 and r[85] <= 86:
                steps += r[85]*.25
            lead = r[26] + speed*direction*steps
            right = 130 - 16*(width-1)
            if lead > right:
                lead = 2*right-lead
            if lead < 22:
                lead = 44-lead
            pos = lead + 16*col
            cost = abs(pos-x) + max(35-pos, pos-117, 0)*4 + row*27
            if cost < best:
                target, best = pos, cost
            break
    return target-x


def observe(r):
    risks = exposure(r)
    low = min(risks)
    return (max(-4., min(4., aim(r)))/2,
            *(min(3., value-low) for value in risks))


class Pilot:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.w, self.b, self.v, self.c = (data[k] for k in ('w','b','v','c'))

    def act(self, r):
        self.h = np.tanh(observe(r) @ self.w + self.b)
        logits = self.h @ self.v + self.c
        self.last = int(np.argmax(logits))-1
        return ACTIONS[self.last+1]
