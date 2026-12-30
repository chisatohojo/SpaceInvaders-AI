"""Illustrations selected after all evaluations. Never used for training or validation."""
from phase20.common import read,save
from phase20.evaluate import save_trace
from . import TARGET,RESULT,LIMIT,model
from .evaluate import play
from .analysis import SERIES


def main():
    pool={}
    for code in TARGET:
        run=f"M1-{code}-S3"
        pool[code]={x["seed"]:x for x in read(RESULT/run/"plus.json") if x["step"]==LIMIT}
    seeds=[k for k,x in pool["E2"].items() if x["clears"]]
    seed=max(seeds,key=lambda s:sum(pool[c][s]["kills"] for c in ("E0","E1","P1")))
    records={}
    for code in TARGET:
        run=f"M1-{code}-S3"
        game=play((run,"plus",LIMIT,"S",seed))
        assert all(game[k]==v for k,v in pool[code][seed].items())
        save_trace(RESULT/"replays"/f"matched_{code}.json",game,run,model(run,LIMIT))
        records[code]=pool[code][seed]
    save(RESULT/"matched.json",records)
    print([(k,x["seed"],x["score"],x["kills"]) for k,x in records.items()])
    items=read(RESULT/"plus.json")
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 650" width="1160" height="650">',
         '<rect width="1160" height="650" fill="#f5f8fb"/><g font-family="Meiryo, sans-serif" fill="#112b40">']
    def text(x,y,title,size=16,color="#112b40",weight=400):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">{title}</text>')
    text(44,48,"第1面の攻略を「30体まで」と「残り6体」に分ける",26,weight=700)
    text(44,84,"S+   /   1モデルあたり共通1,000試合　・　点は3モデル合計の割合　・　横線はゲームseedによる95%区間")
    for i,(metric,title,high) in enumerate([("30","30体到達率",35),("30→36","到達後の突破率",15),("clear","全試合の突破率",2.5)]):
        x=184+323*i
        text(x,138,title,20,weight=700)
        for j in range(3):
            left=x+95*j
            out.append(f'<path d="M{left} 185V570" stroke="#d7e1ea"/>')
            text(left-6,171,f"{high*j/2:g}%",14)
        for j,role in enumerate(("Final","Best")):
            for k,code in enumerate(TARGET):
                color=SERIES["M1-"+code][0]
                y=215+j*203+42*k
                if i==0:
                    text(44,y+6,role+"   "+code,17,color,700)
                r=next(z for z in items if z["run"]=="all" and z["role"]==role and z["method"]==code and z["metric"]==metric)
                lo,mid,hi=[x+190*r[key]*100/high for key in ("low","share","high")]
                out.append(f'<path d="M{lo} {y}H{hi}" stroke="{color}" stroke-width="3"/><circle cx="{mid}" cy="{y}" r="6" fill="{color}"/>')
                text(x+204,y+6,f'{r["share"]:.2%}',16,color,700)
    text(44,616,"Final は500万手。Best は検証20試合の平均点で選択。各列の目盛りは異なる。",16)
    out.append('</g></svg>')
    (RESULT/"comparison.svg").write_text("\n".join(out)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
