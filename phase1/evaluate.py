import json
from collections import Counter
from dataclasses import asdict
from multiprocessing import get_context
from statistics import mean, median, pstdev

from .episodes import BASELINES, MODELS, digest, run
from .reports import chart, folder, table
from .settings import Config, SEEDS, PROTOCOLS


def summarize(rows):
    scores = [r["score"] for r in rows]
    reasons = Counter(r["reason"] for r in rows)
    steps = sum(r["steps"] for r in rows)
    return dict(protocol=rows[0]["protocol"], model=rows[0]["model"], n=len(rows),
                mean_score=mean(scores), median=median(scores), best=max(scores), worst=min(scores),
                std=pstdev(scores), mean_kills=mean(r["kills"] for r in rows),
                mean_seconds=mean(r["seconds"] for r in rows), mean_stage=mean(r["stage"] for r in rows),
                **{f"clear{i}_pct": 100*mean(r["clears"] >= i for r in rows) for i in (1, 2, 3)},
                perfect_first_pct=100*mean(r["perfect_first"] for r in rows),
                **{k: reasons[k] for k in ("stage_goal", "game_over", "time_limit")},
                inference_per_s=steps/sum(r["inference_s"] for r in rows),
                env_steps_per_s=steps/sum(r["env_s"] for r in rows))


def evaluate(workers=6, path=None):
    out = folder("evaluation", path)
    configs = {k: Config(**p) for k, p in PROTOCOLS.items()}
    meta = dict(config={k: asdict(v) for k, v in configs.items()}, workers=workers,
                weights={p: digest(p) for p in MODELS.values()})
    (out/"settings.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    all_rows, summary = [], []
    with get_context("spawn").Pool(workers) as pool:
        for key, config in configs.items():
            for model in BASELINES:
                jobs = [(model, seed, config, out/"replays"/f"{key}-{model}-{seed}.json")
                        for seed in SEEDS[key]]
                rows = pool.starmap(run, jobs, chunksize=1)
                for row in rows:
                    row["protocol"] = key
                all_rows.extend(rows)
                summary.append(summarize(rows))
                table(out, "games", all_rows)
                table(out, "summary", summary)
                print(key, model, summary[-1]["mean_score"], flush=True)
    plots(out, summary)
    print(out)


def plots(out, summary):
    groups = {
        "comparison": ("mean_score", "clear1_pct", "mean_seconds"),
        "scores": ("median", "best", "worst", "std"),
        "progress": ("mean_kills", "mean_stage", "perfect_first_pct"),
        "endurance": ("clear1_pct", "clear2_pct", "clear3_pct"),
        "endings": ("stage_goal", "game_over", "time_limit"),
        "speed": ("inference_per_s", "env_steps_per_s"),
    }
    for name, fields in groups.items():
        rows = [r for r in summary if name != "endurance" or r["protocol"] == "L"]
        title = "SpaceInvaders-AI   /   " + ("L: endurance" if name == "endurance" else
                                           "S: wave 1     L: endurance")
        if name == "endings":
            title += "     /     episode counts"
        panels = [(key.replace("_pct", " (%)").replace("_", " ").capitalize(),
                   [r[key] for r in rows], 100 if key.endswith("_pct") else None)
                  for key in fields]
        chart(out/f"{name}.svg", title, panels,
              [f'{r["protocol"]}   /   {r["model"]}' for r in rows])
