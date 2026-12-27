"""Audit all reported episodes by feeding recorded commands back to ALE."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

from .episodes import BASELINES, replay
from .evaluate import summarize
from .settings import SEEDS


def verify(folder, workers=6):
    games = json.loads((folder/"games.json").read_text())
    summary = json.loads((folder/"summary.json").read_text())
    expected = []
    paths = []
    for protocol in ("S", "L"):
        for model in BASELINES:
            rows = [r for r in games if (r["protocol"], r["model"]) == (protocol, model)]
            if [r["seed"] for r in rows] != list(SEEDS[protocol]):
                raise ValueError(f"Missing or duplicated seeds: {protocol} {model}")
            expected.append(summarize(rows))
    if summary != expected:
        raise ValueError("Summary mismatch")
    for row in games:
        paths.append(folder/"replays"/'{protocol}-{model}-{seed}.json'.format(**row))
    with get_context("spawn").Pool(workers) as pool:
        for row, result, path in zip(games, pool.imap(replay, paths), paths):
            if any(row[k] != v for k, v in result.items()):
                raise ValueError(f"Episode mismatch: {path}")
    print(f"Verified {len(games)} replays and {len(summary)} summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    verify(args.folder, args.workers)
