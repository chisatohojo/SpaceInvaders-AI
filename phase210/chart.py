"""Compact comparison of direct measurements and observed sampling ratios."""
from . import RESULT,ALPHA,LIMIT
from phase20.common import read


def main():
    scores=read(RESULT/"summary.json")["scores"]
    categories=read(RESULT/"per_summary.json")["composition"]
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 688" width="1100" height="688">',
         '<rect width="1100" height="688" fill="#f6f9fb"/><g font-family="Meiryo,sans-serif" fill="#142d46">']
    def label(x,y,s,n=16,c="#163452",weight=400):
        out.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{n}" font-weight="{weight}">{s}</text>')
    label(42,50,"優先度指数αと独立耐久の成績",26,weight=700)
    label(42,84,"各条件は学習3ラン × 100試合。Bestは検証平均点だけで選択。下段の倍率は抽出割合 ÷ 登録割合。")
    colors=["#214f99","#008067","#ba561a","#8451a5"]
    for j,(title,key,scale) in enumerate([("500万手の平均点","Final",550),("Bestの平均点","Best",550),
                                          ("残敵6体以下の抽出倍率","few",1.1),("50点以上の抽出倍率","large",22)]):
        x=42+525*(j%2)
        y=144+256*(j//2)
        label(x,y,title,21,weight=700)
        for i,k in enumerate(ALPHA):
            yy=y+45+44*i
            label(x,yy,"均等" if i==0 else f"α={ALPHA[k]}")
            if j<2:
                val=next(g["mean_score"] for g in scores if g["architecture"][3:]==k and g["kind"]=="L"
                         and g["dataset"]=="independent" and g["run"]=="all"
                         and g["role"]==(LIMIT if not j else "Best"))
            else:
                val=1 if not i else next(g["ratio"] for g in categories if g["architecture"][3:]==k and
                                      g["run"]=="all" and g["category"]==key)
            width=321*val/scale
            out.append(f'<rect x="{x+83}" y="{yy-18}" width="{width:.2f}" height="22" rx="3" fill="{colors[i]}"/>')
            suffix="*" if not i and j>=2 else ""
            label(x+92+width,yy,f"{val:.2f}{suffix}",16,colors[i],700)
    label(42,653,"* 均等抽出は在庫構成が登録構成に等しい場合の理論目安。P0の過去の抽出履歴は未計測。",15)
    (RESULT/"comparison.svg").write_text("\n".join(out+["</g></svg>"]),encoding="utf8")


if __name__=="__main__":
    main()
