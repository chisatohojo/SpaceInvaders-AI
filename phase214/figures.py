"""Render the registered S+ Best estimates as a standalone Japanese SVG."""
from phase20.common import read
from . import METHODS,RESULT
from .detail import BINS
from .analysis import COLORS


def main():
    rows=read(RESULT/"remaining.json")
    reach=read(RESULT/"reach.json")
    data=[r for r in rows if r["role"]=="Best" and r["run"]=="all" and r["dataset"]=="plus" and r["stage"]==1]
    rates=[r for r in reach if r["role"]=="Best" and r["run"]=="all" and r["dataset"]=="plus"]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 810" width="1440" height="810">',
         '<rect width="1440" height="810" fill="#f5f8fb"/><g font-family="Meiryo, sans-serif" fill="#16304a">']
    def text(x,y,label,size=20,weight=400,color="#16304a",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{label}</text>')
    def line(x,y,x1,y1,color="#d3dfe8",width=1):
        svg.append(f'<path d="M{x} {y} L{x1} {y1}" stroke="{color}" stroke-width="{width}"/>')
    text(55,62,"O4-X は中盤で多く命中し、残り6体から伸び悩む",33,700)
    text(55,106,"第1面  /  検証 Best  /  S+ 各3,000試合  /  学習3 seed 合算",21)
    text(55,176,"発射時の残敵数と推定命中率",23,700)
    text(935,176,"到達後の条件付き突破率",23,700)
    for tick in range(0,61,10):
        y=620-tick*6.5
        line(123,y,847,y)
        text(106,y+6,str(tick)+"%",18,anchor="end")
    for i,b in enumerate(BINS):
        x=151+94*i
        text(x,659,b.replace("-","〜"),17,anchor="middle")
    for i,m in enumerate(METHODS):
        color=COLORS[m][0]
        x=956+145*i
        line(x,94,x+35,94,color,5)
        text(x+45,101,m,20,700,color)
        prev=None
        for j,b in enumerate(BINS):
            r=next(v for v in data if v["remaining"]==b and v["method"]==m)
            x=151+j*94
            y=620-r["accuracy"]*650
            if prev:
                line(*prev,x,y,color,3)
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"><title>{m}  {b}  {r["hits"]}/{r["shots"]}</title></circle>')
            prev=x,y
        for j,k in enumerate(("18_to_30","30_to_36","35_to_36")):
            r=next(v for v in rates if v["method"]==m and v["metric"]==k)
            y=258+j*160
            if i==0:
                text(935,y-27,k.replace("_to_"," → ")+" 体",19,700)
            line(938,y+i*31,938+650*r["rate"],y+i*31,color,17)
            text(1334,y+i*31+7,f'{r["rate"]:.2%}',18,700,color,"end")
    line(53,702,1387,702)
    text(55,747,"左は推定発射数に対する推定命中数。右は各区間の開始撃破数に到達した試合を分母とする。",20)
    text(55,782,"SpaceInvaders-AI    /    Phase 2.14    /    remaining.csv  ・  reach.csv",16,color="#54708a")
    svg.append("</g></svg>")
    (RESULT/"accuracy.svg").write_text("\n".join(svg)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
