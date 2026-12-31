"""Historical comparison restricted to identical formal S/L games and validation."""
from statistics import mean
from phase20.common import read,save
from phase20.analysis import table
from phase210 import RESULT as SWEEP,folder as sweep
from . import RESULT,folder,LIMIT
from .tables import table as md


def main():
    current=read(RESULT/"summary.json")
    old=read(SWEEP/"summary.json")
    rows=[]
    for code in ("E0","P2","P3","P1","E1","E2","E3","E4"):
        prior=code in ("P2","P3")
        source=old if prior else current
        path=sweep if prior else folder
        arch="M1-"+code
        def select(name):
            return [x for x in source[name] if x["architecture"]==arch]
        done=[read(path(arch+"-S"+str(i))/"done.json") for i in (1,2,3)]
        assert sum(x["steps"] for x in done)==15000000
        st=[r for r in select("stability") if r["run"]!="all"]
        for role in (LIMIT,"Best"):
            def metric(name,kind,**where):
                return next(x for x in select(name) if x["dataset"]=="formal" and x["kind"]==kind
                    and x["role"]==role and x["run"]=="all" and all(x[k]==v for k,v in where.items()))
            a=metric("scores","L")
            b=metric("scores","S")
            h=metric("reach","S",start=0,end=30)
            q=metric("accuracy","S",low=1)
            rows.append(dict(code=code,source="phase210" if prior else "phase212",role="Best" if role=="Best" else "Final",
                steps_s=15000000/sum(x["train_s"] for x in done),auc=mean(x["normalized_auc"] for x in st),
                loss=mean(x["loss_from_best"] for x in st),score=a["mean_score"],sd=a["seed_sd"],
                clears=b["n_clear1"],n=b["n"],late=h["count"],accuracy=q["accuracy"],
                launches=q["launches"],hits=q["hits"]))
    table("history",rows,RESULT)
    save(RESULT/"history.json",rows)
    text=["# 経験再生8方式の共通評価","Sは各300試合、Lは各90試合。P2（α=0.2）・P3（α=0.4）はPhase 2.10の正式評価、他はPhase 2.12の正式評価。同じ正式seedだけで比較。速度は各実験当時の学習手数÷学習秒数。環境負荷や計測処理も異なる。AUCは検証平均点の台形積分÷500万。低下は検証BestからFinalまで。SDはLの学習seed間。終盤の命中はSの推定値。"]
    for role in ("Final","Best"):
        text.extend(["## "+role,md("方式 手/秒 AUC 低下 L平均 LのSD S突破 S30体到達 S終盤命中",
           ([x["code"],x["steps_s"],x["auc"],x["loss"],x["score"],x["sd"],x["clears"],x["late"],
             f'{x["hits"]}/{x["launches"]}'] for x in rows if x["role"]==role))])
    (RESULT/"history.md").write_text("\n\n".join(text)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
