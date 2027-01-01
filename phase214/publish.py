"""Small derived exhibits from the frozen aggregates; no ALE or learning."""
from statistics import pstdev
from phase20.analysis import table
from phase20.common import read
from . import RESULT,METHODS
from .analysis import wilson,COLORS,ROLES


def publish():
    scores=read(RESULT/"scores.json")
    rates=[]
    for r in scores:
        if r["dataset"]=="follow":
            continue
        for k in ("clear1","clear2","clear3","perfect","timeout"):
            d={a:r[a] for a in ("method","dataset","role","run")}
            lo,hi=wilson(r[k],r["n"])
            rates.append(dict(d,event=k,x=r[k],n=r["n"],rate=r[k]/r["n"],low=lo,high=hi))
    table("stage_rates",rates,RESULT)
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 670" width="1160" height="670">',
         '<rect width="1160" height="670" fill="#f4f7fb"/><g font-family="Meiryo, sans-serif" fill="#132b42">']
    def text(x,y,s,size=16,bold=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{s}</text>')
    text(40,51,"敵配置入力と第1面突破・耐久得点",26,700)
    text(40,89,"共通ゲームseedで再評価　｜　左は各3,000試合、右は各300試合　｜　棒は3学習seed合算、白丸は各学習seed")
    for x,label in [(215,"S+ 第1面突破率"),(713,"独立L 平均生得点")]:
        text(x,142,label,20,700)
    xmax=max(5,int(max(r["clear1"]*100/r["n"] for r in scores if r["dataset"]=="plus"))+1)
    ymax=max(600,100*(1+int(max(r["score"] for r in scores if r["dataset"]=="independentL")/100)))
    rows=[]
    for i,role in enumerate(ROLES):
        for j,key in enumerate(METHODS):
            y=201+219*i+61*j
            color=COLORS[key][0]
            if not j:
                text(35,y+5,role,17,700)
            text(105,y+5,key,16,700)
            row=dict(method=key,role=role)
            for x,ds,field,hi in [(215,"plus","clear1",xmax/100),(713,"independentL","score",ymax)]:
                src=[r for r in scores if r["method"]==key and r["dataset"]==ds and r["role"]==role]
                val=lambda r:r[field]/(r["n"] if ds=="plus" else 1)
                trials=[val(r) for r in src if r["run"]!="all"]
                value=next(val(r) for r in src if r["run"]=="all")
                row[ds]=value
                row[ds+"_sd"]=pstdev(trials)
                label=f"{value:.2%}" if ds=="plus" else f"{value:.2f}"
                out.append(f'<rect x="{x}" y="{y-12}" width="337" height="24" fill="#e2e9f0"/>')
                out.append(f'<rect x="{x}" y="{y-12}" width="{337*value/hi}" height="24" fill="{color}"/>')
                for z in trials:
                    out.append(f'<circle cx="{x+337*z/hi}" cy="{y}" r="5" fill="white" stroke="#172a3b" stroke-width="1.6"/>')
                text(x+352,y+6,label,17,700)
            rows.append(row)
    text(40,612,f"第1面突破率の横軸は0〜{xmax}%、平均生得点は0〜{ymax}点。白丸は重なる場合がある。")
    text(40,640,"Best は検証平均生得点で選んだモデル。Final は500万手モデル。追跡した第2面の得点は含まない。")
    out.append("</g></svg>")
    (RESULT/"comparison.svg").write_text("\n".join(out)+"\n",encoding="utf8")
    table("primary",rows,RESULT)


if __name__=="__main__":
    publish()
