import argparse
import os
from dataclasses import replace
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from .episodes import BASELINES, replay, run
from .settings import Config
from .reports import folder


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True, dest="command")
    play = sub.add_parser("play")
    play.add_argument("--model", choices=BASELINES, default="B4")
    play.add_argument("--config", default="config/default.json")
    play.add_argument("--seed", type=int, default=5100021)
    play.add_argument("--limit", type=int)
    play.add_argument("--goal", type=int)
    play.add_argument("--out")
    review = sub.add_parser("replay")
    review.add_argument("path", nargs="?", default="research/showcase.json")
    review.add_argument("--record")
    review.add_argument("--height", type=int, choices=[720, 1080, 2160], default=720)
    review.add_argument("--seconds", type=int)
    for item in (play, review):
        item.add_argument("--headless", action="store_true")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--workers", type=int, default=6)
    bench = sub.add_parser("benchmark")
    bench.add_argument("--seconds", type=float, default=6)
    bench.add_argument("--train", action="store_true")
    bench.add_argument("--counts", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    for item in (evaluate, bench):
        item.add_argument("--out")
    args = parser.parse_args()
    if args.command == "play":
        config = Config.load(args.config)
        if args.limit is not None:
            config = replace(config, max_steps=args.limit)
        if args.goal is not None:
            config = replace(config, goal=args.goal)
        path = Path(args.out) if args.out else folder("play") / "replay.json"
        print(run(args.model, args.seed, config, path, None if args.headless else "human"))
        print(path)
    elif args.command == "replay":
        if args.record:
            from .video import export
            print(export(args.path, args.record, args.height, args.seconds))
        else:
            print(replay(args.path, None if args.headless else "human"))
    elif args.command == "evaluate":
        from .evaluate import evaluate
        evaluate(args.workers, args.out)
    else:
        from .performance import benchmark
        benchmark(args.counts, args.seconds, args.train, args.out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped")
