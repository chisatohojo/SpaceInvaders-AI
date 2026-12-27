"""Correlate candidate RAM fields with the pixels from the same ALE frames."""
import json
from collections import Counter

import numpy as np

from agent import game
from .env import CODES


def probe():
    e = game(5100021, sticky=0, skip=1)
    counts = Counter()
    seen = {}
    previous = e.getScreenRGB()[:, :, 0].copy()
    last_areas = [112] * 3
    for i in range(1800):
        e.act(11 if i < 210 else 12)
        ram = e.getRAM().tolist()
        red = e.getScreenRGB()[:, :, 0]
        counts["mask_matches"] += int(sum(v.bit_count() for v in ram[18:24]) == ram[17])
        for wall, x in enumerate((42, 74, 106)):
            start = 43 + wall*9
            area = sum(v.bit_count() for v in ram[start:start+9]) * 2
            actual = int(np.count_nonzero(red[157:175, x:x+8] == 181))
            counts[f"wall{wall}_matches"] += int(area == actual)
            counts[f"wall{wall}_previous_matches"] += int(last_areas[wall] == actual)
            last_areas[wall] = area
            seen.setdefault(f"wall{wall}_areas", set()).add(area)
        row, col = np.where(red[185:195] == 50)
        if len(col):
            counts["player_visible"] += 1
            counts["player_matches"] += int(abs(int(col.min()) - ram[28] + 1) <= 1)
        row, col = np.where(red == 134)
        if len(col) and ram[23] & 1:
            counts["formation_visible"] += 1
            counts["formation_matches"] += int(abs(int(col.min()) - ram[26] + 1) <= 1
                                               and abs(int(row.min()) - 31 - 2*ram[16]) <= 2)
        # Multiplexed grey projectiles. Allow timing offsets near spawn/hit.
        for name, xi, yi in (("enemy1", 83, 81), ("enemy2", 84, 82), ("player_shot", 87, 85)):
            x, y = ram[xi]-2, ram[yi]*2
            if not (0 <= x < 160 and 30 < y < 175):
                continue
            counts[name+"_active"] += 1
            visible = np.any(red[y+2:y+15, x] == 142)
            if visible:
                counts[name+"_matches"] += 1
                seen.setdefault(name+"_x", set()).add(x)
            if visible or np.any(previous[y+2:y+15, x] == 142):
                counts[name+"_two_frames"] += 1
        previous = red.copy()
        if e.game_over():
            break
    return dict(seed=5100021, sticky=0, frames=i+1,
                minimal={a.name: int(a) for a in e.getMinimalActionSet()},
                actions={k: list(map(int, v)) for k, v in CODES.items()},
                counts=counts, distinct={k: len(v) for k, v in seen.items()})


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
