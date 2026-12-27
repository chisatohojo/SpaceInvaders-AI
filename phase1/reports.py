import csv
import json
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape


def folder(name, path=None):
    out = Path(path) if path else Path("outputs") / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def table(out, name, rows):
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def chart(path, title, panels, labels):
    width = 220 + len(panels) * 380
    height = 128 + len(labels) * 39
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#102235"/>',
             '<g font-family="Segoe UI, sans-serif" font-size="16" fill="#eff5fa">',
             f'<text x="26" y="38" font-size="22" font-weight="bold">{escape(title)}</text>']
    for i, label in enumerate(labels):
        parts.append(f'<text x="26" y="{117+i*39}">{escape(label)}</text>')
    for col, (heading, values, limit) in enumerate(panels):
        x = 210 + col*380
        parts.append(f'<text x="{x}" y="80" fill="#a9c8dd">{escape(heading)}</text>')
        for i, val in enumerate(values):
            length = 240 * val / (limit or max(values) or 1)
            y = 101 + i*39
            color = "#ffbd69" if labels[i].startswith(("L ", "NN-")) else "#4cddc5"
            parts.append(f'<rect x="{x}" y="{y}" width="{length:.2f}" height="18" fill="{color}"/>'
                         f'<text x="{x+length+7:.2f}" y="{y+16}">{val:,.2f}</text>')
    path.write_text("".join(parts) + "</g></svg>", encoding="utf-8")
