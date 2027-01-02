"""Rebuildable SVGs. Numeric source points are kept in the plotted geometry and index."""
from collections import defaultdict
from html import escape
from statistics import mean
from xml.etree import ElementTree as ET
import csv
import math
from phase20.common import read,save
from . import WORK,RESULT,METHODS,GROUPS,MARKS,LIMIT
from .io import load,table
from .evaluate import stream
from .counter import filename,NAMES

COLORS=("#056a87","#c04425","#7072c6","#268954","#af6c08","#a93b78")
FONT="Meiryo, Yu Gothic, sans-serif"


class Charts:
    def __init__(self):
        self.rows=[]
        self.paths=[]

    def draw(self,key,title,unit,series,categories=None):
        valid=[float(b) for vals in series.values() for a,b in vals if b not in ("",None)]
        if not valid:
            return
        hi,lo=max(valid),min(valid)
        margin=max(1e-6,(hi-lo)*.12) if hi!=lo else .5
        hi+=margin
        lo-=margin
        xs=[float(a) for data in series.values() for a,b in data]
        start,end=min(xs),max(xs)
        def xx(a):
            return 115+992*(float(a)-start)/max(1,end-start)
        def yy(v):
            return 485-(float(v)-lo)/(hi-lo)*330
        svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 566" width="1160" height="566">',
             f'<rect width="1160" height="566" rx="20" fill="#f7f9fc"/><g font-family="{FONT}" fill="#152a42">']
        def label(x,y,s,n=16,anchor="start"):
            svg.append(f'<text x="{x}" y="{y}" font-size="{n}" text-anchor="{anchor}">{escape(str(s))}</text>')
        label(48,32,"SPACEINVADERS-AI     /     2.15",14)
        label(48,74,title,27)
        label(1110,72,unit,17,"end")
        for j in range(6):
            v=lo+(hi-lo)*j/5
            y=yy(v)
            svg.append(f'<path d="M115 {y}H1107" stroke="#ccd8e6"/>')
            label(102,y+6,f"{v:.4g}",15,"end")
        if hi>0>lo:
            svg.append(f'<path d="M115 {yy(0)}H1107" stroke="#95a5b9" stroke-dasharray="5 5"/>')
        axis=sorted(set(xs))
        if len(axis)>13:
            stride=math.ceil(len(axis)/10)
            axis=axis[::stride]
            if axis[-1]!=end:
                axis.append(end)
        for x in axis:
            label(xx(x),521,categories[int(x)] if categories else f"{x:g}",15,"middle")
        offset=55
        points=[]
        for j,(name,seq) in enumerate(series.items()):
            color=COLORS[j%len(COLORS)]
            svg.append(f'<rect x="{offset}" y="106" width="18" height="4" fill="{color}"/>')
            label(offset+28,114,name,16)
            offset+=max(120,min(260,60+len(name)*13))
            line=[]
            for x,y in seq:
                if y in ("",None):
                    line.append(None)
                    continue
                x,y=float(x),float(y)
                row=dict(chart=key,series=name,x=x,y=y)
                self.rows.append(row)
                points.append((x,y))
                flag="M" if not line or line[-1] is None else "L"
                line.append(f"{flag}{xx(x):.4f},{yy(y):.4f}")
                svg.append(f'<circle cx="{xx(x):.4f}" cy="{yy(y):.4f}" r="{3 if len(seq)<80 else 1}" fill="{color}" data-x="{x}" data-y="{y}"><title>{escape(name)} {x:g} · {y:.6g}</title></circle>')
            svg.append(f'<path d="{" ".join(s for s in line if s)}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        svg.append("</g></svg>")
        path=RESULT/"graphs"/(key+".svg")
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(svg)+"\n",encoding="utf8")
        parsed=ET.parse(path).findall(".//{*}circle")
        assert [(float(c.get("data-x")),float(c.get("data-y"))) for c in parsed]==points
        assert all(abs(float(c.get("cy"))-yy(y))<.0001 and abs(float(c.get("cx"))-xx(x))<.0001
                   for c,(x,y) in zip(parsed,points))
        self.paths.append(key)


def plots():
    c=Charts()
    curve=defaultdict(dict)
    for row in load("curves"):
        curve[row["run"]][int(row["step"])]=float(row["score"])
    for k,ids in GROUPS.items():
        c.draw("learning_"+k,"検証平均点の推移　群 "+k,"横軸 万手 ／ 縦軸 点",
            {m:[(s/10000,mean(curve[f"{m}-S{i}"][s] for i in ids)) for s in MARKS] for m in METHODS})
    for m in METHODS:
        c.draw("learning_"+m,m+"　全学習seed","万手 ／ 点",
            {f"S{i}":[(s/10000,v) for s,v in curve[f"{m}-S{i}"].items()] for i in GROUPS["C"]})
    scores=list(load("scores"))
    seeds=range(1,7)
    def lines(rows,fn,field):
        return {m:[(i,next(r[field] for r in rows if fn(r,m,i))) for i in seeds] for m in METHODS}
    def perf(role):
        return lines(scores,lambda r,m,i:r["method"]==m and r["group"]==f"S{i}" and r["dataset"]=="IL" and r["role"]==role,"score")
    for role in ("Best","Final"):
        c.draw(role,role+"　独立L 平均生得点","学習seed ／ 点",perf(role))
    c.draw("both","独立L　検証選択と最終モデル","学習seed ／ 点",{m+" "+r:seq for r in ("Best","Final") for m,seq in perf(r).items()})
    for k in ("paired","leave_one_out"):
        rows=list(load(k))
        c.draw(k,"独立L　O4-X − O1"+("　1組ずつ除外" if k!="paired" else "　対応差"),
            ("除外" if k!="paired" else "")+"学習seed ／ 点",
            {r:[(int(a.get("seed",a.get("excluded"))),a.get("diff",a.get("mean"))) for a in rows
                if a["dataset"]=="IL" and a["metric"]=="score" and a["role"]==r] for r in ("Best","Final")})
    st=list(load("stability"))
    for k,title,start in (("auc","全期間 正規化面積",0),("sd","400〜500万手 検証点数の標準偏差",4000000),("drawdown","全期間 最大ドローダウン",0)):
        c.draw(k,title,"学習seed ／ 点",lines(st,lambda r,m,i:r["run"]==f"{m}-S{i}" and int(r["start"])==start and int(r["end"])==LIMIT,k))
    def series(file,selector,x,y,roles=("Best","Final")):
        a=list(load(file))
        return {m+" "+r:sorted((x(d),y(d)) for d in a if d["method"]==m and d["role"]==r and d["group"]=="C" and selector(d))
            for r in roles for m in METHODS}
    pct=lambda r:float(r["rate"])*100 if r["rate"] else None
    c.draw("reach","S+　撃破数別到達率　全6組","累計撃破 ／ %",series("reach",lambda r:r["dataset"]=="plus" and r["target"].isdigit(),lambda r:int(r["target"]),pct))
    for key,title,unit in (("rate","推定命中率","%"),("seconds","総滞在時間","秒"),("mean_nearest","最寄り敵との横距離","RAM座標")):
        c.draw(key,"S+　第1面終盤 "+title,"残敵数 ／ "+unit,series("remaining",
            lambda r:r["dataset"]=="plus" and r["stage"]=="1" and r["remaining"].isdigit(),
            lambda r:int(r["remaining"]),pct if key=="rate" else lambda r:r[key]))
    c.draw("deep","第2面操作試合の攻略深度","累計撃破 ／ %",series("playable",lambda r:r["base"]=="play2" and
        r["target"].isdigit() and int(r["target"])<=80,lambda r:int(r["target"]),pct))
    transfers=list(load("transfer_rates"))
    events=["B","C","D","survival_300","hit"]
    c.draw("transfer","第1面突破後　全追跡試合","%",{phase:[(j,pct(next(r for r in transfers if r["stage"]=="1" and r["phase"]==phase and r["event"]==k)))
        for j,k in enumerate(events)] for phase in ("2.14","2.15")},["出現","操作","初撃破","300F生存","被弾候補"])
    c.draw("loss","移行時の被弾候補別　次面操作なし","%",{phase:[(j,pct(next(r for r in transfers if r["stage"]=="1" and r["phase"]==phase and r["event"]==k)))
        for j,k in enumerate(("no_control_without_hit","no_control_with_hit"))] for phase in ("2.14","2.15")},["候補なし","候補あり"])
    from .detail import LABELS
    vals=list(load("values"))
    base=lambda r:r["reason"]=="game_over" and r["group"]=="C" and r["role"]=="Best"
    scopes=["early","mid","late","one","transition","stage2"]
    c.draw("mc","Best 独立L　選択Qと実測収益　完走のみ","生得点尺度",
        {m+" "+k:[(j,next((r[k] for r in vals if base(r) and r["method"]==m and r["scope"]==v),None))
            for j,v in enumerate(scopes)] for m in METHODS for k in ("chosen","mc")},["序盤","中盤","終盤","最後1体","面移行","第2面"])
    c.draw("gap","Best 独立L　上位2指示のQ値差","完走時の判断回数",
        {m:[(j,next((r["n"] for r in vals if base(r) and r["method"]==m and r["scope"]==v),0))
            for j,v in enumerate(LABELS)] for m in METHODS},LABELS)
    c.draw("actions","独立L　行動指示割合","%",{r["method"]+" "+r["role"]:[(j,100*int(r[f"a{j}"])/int(r["steps"])) for j in range(6)]
        for r in scores if r["group"]=="C" and r["dataset"]=="IL" and r["role"] in ("Best","Final")},NAMES)
    with (WORK/"resources.csv").open(encoding="utf8") as f:
        sample=[r for j,r in enumerate(csv.DictReader(f)) if j%60==0 and r["group"]=="train" and r["speed"]]
    for k,title,names,unit in (("memory","正式学習時のメモリ",["available","commit","rss"],"MiB"),
            ("speed","正式学習　ラン内平均速度",["speed"],"手/秒"),("cumulative","累計正式学習量",["total"],"百万手")):
        c.draw(k,title,"経過 h ／ "+unit,{n:[((float(r["time"])-float(sample[0]["time"]))/3600,
            float(r[n]) if n!="total" else 240+float(r[n])/1e6) for r in sample] for n in names})
    data=list(load("counterfactual"))[1:]
    c.draw("cf_q","参考実験　第2,000手のQ値","Q",{"Q":list(enumerate(data[0][k] for k in NAMES))},NAMES)
    c.draw("cf_results","参考実験　介入指示別の結果","体・得点÷20",{n:[(j,float(r[n])/scale) for j,r in enumerate(data)] for n,scale in (("score",20),("kills",1))},NAMES)
    for key,title in (("player","自機X"),("x1","敵弾候補1 X"),("y1","敵弾候補1 Y"),("x2","敵弾候補2 X"),("y2","敵弾候補2 Y"),
                      ("score","得点"),("lives","残機"),("kills","撃破数")):
        end=8040 if key in ("player","x1","y1","x2","y2") else 8713
        c.draw("cf_"+key,"参考実験　"+title,"フレーム番号",{n:[(r["f"],r[key]) for r in stream(filename(i).with_suffix(".jsonl.gz"))
             if 7970<=r["f"]<=end] for i,n in enumerate(NAMES)})
    table("figure_points",c.rows)
    assert all(float(r["y"])==a["y"] for r,a in zip(load("figure_points"),c.rows,strict=True))
    save(RESULT/"charts.json",dict(charts=c.paths,points=len(c.rows),svg_coordinates_verified=True))
