"""Paired game-seed bootstrap of fixed-model S+ contrasts. No training or selection."""
from collections import defaultdict
from statistics import mean
import numpy as np
from phase20.common import read,save
from phase20.analysis import table
from phase20.plot import graph
from . import ALL,TARGET,RESULT,LIMIT,PLUS
from .analysis import SERIES
from .plus import measures
from .tables import table as md


def paired():
    idx=np.random.default_rng(211).integers(len(PLUS),size=(2000,len(PLUS)),dtype=np.int32)
    for role in ("Final","Best"):
        control={}
        for code in TARGET:
            samples=defaultdict(list)
            for r in ALL:
                if r[3:5]!=code:
                    continue
                step=LIMIT if role=="Final" else read(RESULT/r/"selection.json")["best"]
                part=[x for x in read(RESULT/r/"plus.json") if x["step"]==step]
                assert [x["seed"] for x in part]==list(PLUS)
                for key,x,y in measures(part):
                    samples[key].append((x,y))
            for key,items in samples.items():
                x,y=map(sum,zip(*items))
                a,b=x[idx].sum(1),y[idx].sum(1)
                valid=b>0
                boot=np.divide(a,b,out=np.full(len(b),np.nan),where=valid)
                value=x.sum()/y.sum() if y.sum() else np.nan
                if code=="E0":
                    control[key]=value,boot
                    continue
                base,ref=control[key]
                delta=100*(boot-ref)
                low,high=np.nanpercentile(delta,[2.5,97.5])
                yield dict(role=role,method=code,metric=key,points=float(100*(value-base)),
                           low=float(low),high=float(high),valid=int(np.isfinite(delta).sum()))


def report():
    pairs=list(paired())
    table("contrasts",pairs,RESULT)
    save(RESULT/"contrasts.json",pairs)
    rows=[x for x in read(RESULT/"endgame.json") if x["source"]=="plus" and x["stage"]==1]
    plus=read(RESULT/"plus.json")
    lines=["# 終盤の経過と第1面突破　S+","[研究記録](README.md) ・ [モデル別の比率と区間](plus.md)",
        "同じゲームseedを4方式と各学習seedで共有。検証Bestと500万手Finalを別に集計。第2面はS+の対象外。通常の正式・独立Lでも残り6体まで進んだ第2面は0件。",
        "## E0との差（ポイント）","共通の1,000ゲームseedを復元抽出し、各seedで3モデルの結果をまとめたまま分子・分母を再集計。2,000反復の対応差の百分位95%区間。学習seedは固定。多重比較の調整は行っていない。到達する試合の構成はモデルにより異なる。",
        md("時点 方式 指標 差 下限 上限",([r["role"],r["method"],r["metric"],r["points"],r["low"],r["high"]]
           for r in pairs if r["metric"] in ("30","30→36","clear"))),
        "## 残り6体からの経過","地上・最終被弾は推定件数。被弾候補は残機喪失の128フレーム前のマーカーと近傍の敵弾を照合し、候補発生時の残敵数に帰属。成功秒はクリアまで、未突破秒は試合終了または打ち切りまで。移動量はRAM上の自機Xのフレーム間絶対差合計（再出現も含む）。",
        md("時点 方式 到達 突破 成功秒 未突破秒 平均残機 発射 命中 命中率 移動量 端滞在 地上 最終被弾",
           ([x["role"],x["method"],x["n"],x["success"],x["success_s"],x["failed_s"],x["lives"],x["launches"],x["hits"],
             f'{x["accuracy"]:.2%}',x["distance"],f'{x["edge"]:.1%}',x["ground"],x["terminal_hit"]] for x in rows if not x["left"])),
        "## 残敵数別","時間単位は秒。成功は次の1体を倒した区間。失敗は残敵数が変わる前に終了した区間。発射・命中は推定。Vは各判断のQの行動平均。差は上位2行動のQ値差。Aは中心化Advantageの区間内標準偏差。Q・V・Aの集計は各区間を同じ重みで平均した。"]
    for role in ("Final","Best"):
        data=sorted([dict(x,run="M1-"+x["method"],step=7-x["left"]) for x in rows
                     if x["left"] and x["role"]==role],key=lambda x:(x["step"],x["method"]))
        def rate(v):
            return f"{v:.1%}" if v is not None else "―"
        lines.extend(["### "+role,md("残 方式 到達 成功 成功率 平均 中央 最大 成功秒 失敗秒 発射 命中 命中率 V 差 A",
            ([x["left"],x["method"],x["n"],x["success"],rate(x["rate"]),x["seconds"],x["median_s"],x["max_s"],
              x["success_s"],x["failed_s"],x["launches"],x["hits"],rate(x["accuracy"]),x["v"],x["gap"],x["adv_sd"]]
              for x in data)),f"![残敵数別 {role}](late_{role}.svg)"])
        graph(RESULT/f"late_{role}.svg",data,f"S+ 第1面　{role}　残敵数別の行動と成果",
             [("accuracy","推定命中率",True),("rate","次の1体を撃破した割合",True),("seconds","平均滞在時間（秒）",False)],
             SERIES,{k:f"残り{7-k}体" for k in range(1,7)})
    (RESULT/"endgame.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    report()
