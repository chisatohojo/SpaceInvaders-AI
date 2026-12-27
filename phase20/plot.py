"""Fixed-size SVG graphics from measured checkpoints, without smoothing."""
from math import ceil, floor
from xml.sax.saxutils import escape

from .common import RESULT, RUNS, read

PALETTE=["#117e7b","#bd4a19"]
STYLE=["","9 4","2 4"]


def graph(path, rows, title, panels, series=None, ticks=None):
    series=series or {run:(PALETTE[i//3],STYLE[i%3]) for i,run in enumerate(RUNS)}
    ticks=ticks or {k*100000:str(k*10)+"万" if k else "0" for k in range(11)}
    h=108+len(panels)*294
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {h}" width="1080" height="{h}">',
           '<rect width="100%" height="100%" fill="#f5f7f9"/>',
           '<g font-family="Segoe UI, Meiryo, sans-serif" fill="#12243d">']
    def text(x,y,s,size=14,anchor="start",weight="normal"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                     f'font-weight="{weight}">{escape(str(s))}</text>')
    def line(points,c,width=1,style=""):
        attr=f' stroke-dasharray="{style}"' if style else ""
        coords=" ".join(f"{x:.1f},{y:.1f}" for x,y in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{c}" '
                     f'stroke-width="{width}" stroke-linejoin="round"{attr}/>')
    text(36,35,title,22,weight="bold")
    for i,(run,(color,style)) in enumerate(series.items()):
        x=45+996//len(series)*i
        line([(x,69),(x+46,69)],color,3,style)
        text(x+54,74,run,15)
    for idx,(key,caption,pct) in enumerate(panels):
        y0=107+294*idx
        text(37,y0+15,caption,17,weight="bold")
        values=[r[key] for r in rows if r[key] is not None]
        high=1 if pct else ceil(max(values)*1.02*10)/10
        low=0 if pct else min(0,floor(min(values)*10)/10)
        high=max(high,low+.1)
        def ycoord(v):
            return y0+249-207*(v-low)/(high-low)
        def xcoord(v):
            return 98+(v-min(ticks))/(max(ticks)-min(ticks))*924
        for n in range(5):
            val=low+(high-low)*n/4
            y=ycoord(val)
            line([(98,y),(1022,y)],"#cbd7e1")
            label=f"{val:.0%}" if pct else f"{val:.2f}" if high<10 else f"{val:.1f}"
            text(85,y+5,label,13,"end")
        for k,label in ticks.items():
            x=xcoord(k)
            text(x,y0+273,label,13,"middle")
        for run,(color,style) in series.items():
            pts=[(xcoord(r["step"]),ycoord(r[key])) for r in rows if r["run"]==run and r[key] is not None]
            if not pts:
                continue
            line(pts,color,2.4,style)
            if len(pts)<20:
                for x,y in pts:
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
    parts.append("</g></svg>")
    path.write_text("\n".join(parts)+"\n",encoding="utf8")


def plots(rows,runs):
    graph(RESULT/"learning.svg",rows,"検証20試合の推移    /    横軸は累計学習手数",[
        ("mean_score","平均スコア",False),("kills","平均撃破数",False),
        ("seconds","平均生存秒数",False)])
    graph(RESULT/"actions.svg",rows,"検証時の行動    /    全判断に対する比率、探索なし",[
        ("fire","射撃を含む行動",True),("a1","停止射撃",True),
        ("left_move","左移動（射撃を含む）",True),("right_move","右移動（射撃を含む）",True)])
    graph(RESULT/"value.svg",rows,"検証時の行動価値    /    全判断の平均",[
        ("q","選択した行動の Q 値",False),("mc","実際の割引収益",False),
        ("gap","Q 値 − 実際の割引収益",False)])
    history=[dict(r,run=run) for run in runs for r in read(RESULT/run/"history.json")]
    graph(RESULT/"training.svg",history,"学習中の推移    /    1万手ごとの記録",[
        ("mean_score","直近100試合の平均点（探索あり）",False),
        ("loss","直近500更新の Huber 損失",False),
        ("q","直近500更新の平均 Q 値",False)])
