"""Standalone SVGs. Keep value axes separate for unlike reward units."""
from phase20.plot import graph
from . import RESULT
from .analysis import SERIES
from .td import EDGES


def bars(groups,root=RESULT,series=SERIES,caption_text="各条件 3学習seed　　Sは計300試合、Lは計90試合　　点数はゲームの生得点"):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="810" viewBox="0 0 1080 810">',
           '<rect width="1080" height="810" fill="#f5f7f9"/>',
           '<g font-family="Segoe UI, Meiryo, sans-serif" fill="#12243d">']
    def text(x,y,label,size=16,bold=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{label}</text>')
    text(35,42,"Double DQN   /   100万手モデルの比較",24,700)
    text(35,74,caption_text,16)
    rows=[r for r in groups if r["condition"] in series and r["role"]=="Final"]
    for col,(key,caption) in enumerate([("mean_score","平均点"),("kills","平均撃破数")]):
        x=35+col*530
        text(x,119,caption,20,700)
        scale=330/max(r[key] for r in rows)
        for j,(ds,kind) in enumerate([("formal","S"),("formal","L"),("independent","S"),("independent","L")]):
            y=149+j*164 if len(series)==4 else 159+j*162
            text(x,y,("正式" if ds=="formal" else "独立")+f"評価 {kind}",16,600)
            for i,(cond,(color,_)) in enumerate(series.items()):
                row=next(r for r in rows if (r["condition"],r["dataset"],r["kind"])==(cond,ds,kind))
                y0=y+16+(31 if len(series)==4 else 36)*i
                w=scale*row[key]
                text(x,y0+17,cond)
                parts.append(f'<rect x="{x+66}" y="{y0}" width="{w:.2f}" height="21" rx="3" fill="{color}"/>')
                text(x+72+w,y0+17,f'{row[key]:.2f}',16,600)
    parts.append('</g></svg>')
    (root/"scores.svg").write_text("\n".join(parts)+"\n",encoding="utf8")


def plots(groups,avg,hist,thresholds):
    bars(groups)
    curve=[r for r in avg if r["run"] in SERIES]
    graph(RESULT/"learning.svg",curve,"検証20試合、3学習seed平均　／　横軸は累計手数",[
        ("mean_score","実ゲーム平均点",False),("kills","撃破数",False),
        ("sd","学習seedごとの検証平均点の標準偏差",False),("fire","射撃指示率",True)],SERIES)
    qs=[]
    for r in curve:
        for key,label in [("q","最大Q値"),("mc","割引収益")]:
            row=dict(run=label,step=r["step"],R0=None,R1=None,R3=None,raw=None)
            row[r["run"]]=r[key]
            if r["run"]=="R3":
                row["raw"]=r[key]*16
            qs.append(row)
    graph(RESULT/"values.svg",qs,"各モデルの学習報酬で計算した検証値　／　縦軸の単位はパネルごとに異なる",[
        ("R0","R0　生得点",False),("R1","R1　符号報酬",False),("R3","R3　生得点 ÷ 16",False),
        ("raw","R3　生得点換算（16倍）",False)],{"最大Q値":("#23628a",""),"割引収益":("#bd4a19","6 4")})
    hrows=[dict(run=r["run"],step=r["step"],**{k:r["rate"] if r["group"]==k else None
            for k in ("all","scored","zero")}) for r in hist]
    graph(RESULT/"td.svg",hrows,"更新バッチの絶対TD誤差　／　横軸は階級下限、等間隔表示、右端は128以上",[
        ("all","全サンプル",True),("scored","得点あり",True),("zero","無得点",True)],
        {k:SERIES[k] for k in ("R1","R3")},dict(enumerate(map(str,EDGES))))
    reach=[dict(run=r["condition"],step=r["end"],**{k:r["rate"] if r["dataset"]==k else None
            for k in ("formal","independent")}) for r in thresholds if r["role"]=="Final"
            and not r["start"] and r["condition"] in SERIES]
    graph(RESULT/"reach.svg",reach,"評価S　各300試合　／　横軸は撃破数",[
        ("formal","正式評価の到達率",True),("independent","独立評価の到達率",True)],SERIES,
        {r["step"]:str(r["step"]) for r in reach})
