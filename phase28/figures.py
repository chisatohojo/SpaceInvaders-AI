"""Two descriptive charts from the frozen summary and value histogram."""
import csv
from . import RESULT,MILLIONS
from phase20.common import read

COLORS={"M0":"#295880","M1":"#007860"}


def start(title,subtitle,height):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="{height}" viewBox="0 0 1050 {height}">',
            '<rect width="100%" height="100%" fill="#f7fafc"/>',
            '<g fill="#142e43" font-family="Meiryo, sans-serif">',
            f'<text x="44" y="48" font-size="24" font-weight="bold">{title}</text>',
            f'<text x="44" y="81" fill="#4f6474" font-size="15">{subtitle}</text>',
            '<text x="660" y="48" fill="#295880" font-weight="bold">■ M0　通常</text>',
            '<text x="820" y="48" fill="#007860" font-weight="bold">■ M1　Dueling</text>']


def write(name,parts):
    (RESULT/(name+".svg")).write_text("\n".join([*parts,"</g></svg>"]),encoding="utf8")


def plot():
    scores=read(RESULT/"summary.json")["scores"]
    rows=[r for r in scores if r["dataset"]=="independent" and r["run"]=="all" and r["kind"]=="L"]
    parts=start("独立耐久評価　平均得点の比較","各条件300試合　／　Bestは各ランの検証平均点で選定　／　破線は目標400点",640)
    for i,role in enumerate((*MILLIONS,"Best")):
        y=120+i*81
        label="Best" if role=="Best" else str(role//10000)+"万手"
        parts.append(f'<text x="48" y="{y+29}" font-size="17">{label}</text>')
        for j,a in enumerate(COLORS):
            v=next(r["mean_score"] for r in rows if r["architecture"]==a and r["role"]==role)
            w=1.58*v
            parts.extend([f'<rect x="156" y="{y+27*j}" width="{w:.2f}" height="22" rx="3" fill="{COLORS[a]}"/>',
                 f'<text x="{166+w:.2f}" y="{y+17+27*j}" font-size="16" fill="{COLORS[a]}">{v:.2f}</text>'])
    parts.append('<path d="M788 103 V591" stroke="#bd5808" stroke-width="2" stroke-dasharray="5 4"/>')
    write("comparison",parts)
    with (RESULT/"histogram.csv").open(encoding="utf8") as f:
        hist=[r for r in csv.DictReader(f) if r["run"]=="all" and r["dataset"]=="independent" and r["kind"]=="L"]
    parts=start("行動平均Qの分布　独立耐久評価","M1ではVに一致。各区間の手数比率を表示。横軸は区間の下限で、区間幅は一定ではない。",806)
    for j,role in enumerate(("5000000","Best")):
        y0=395+340*j
        parts.append(f'<text x="48" y="{y0-272}" font-size="18" font-weight="bold">{("500万手","Best")[j]}</text>')
        for i in range(6):
            y=y0-50*i
            parts.append(f'<path d="M92 {y} H1000" stroke="#d2dde5"/><text x="45" y="{y+5}" font-size="13">{i*10}%</text>')
        for k,a in enumerate(COLORS):
            rr=[r for r in hist if r["role"]==role and r["architecture"]==a]
            total=sum(int(r["count"]) for r in rr)
            for i,r in enumerate(rr):
                x=108+i*60
                h=500*int(r["count"])/total
                parts.append(f'<rect x="{x+k*20}" width="18" y="{y0-h:.2f}" height="{h:.2f}" fill="{COLORS[a]}"/>')
                if k==0:
                    label=r["lo"].replace("-inf","−∞")
                    parts.append(f'<text x="{x+19}" y="{y0+23}" text-anchor="middle" font-size="13">{label}</text>')
    write("distribution",parts)


if __name__=="__main__":
    plot()
