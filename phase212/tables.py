"""Render the compact reference tables from the frozen game and diagnostic summaries."""
from statistics import mean
from . import RESULT,TARGET,MILLIONS,LIMIT
from phase20.common import read


def table(header,rows):
    lines=[header.split(),["---"]+["---:"]*(len(header.split())-1)]
    for r in rows:
        assert len(r)==len(lines[0])
        lines.append([f"{x:.2f}" if type(x)==float else str(x) if x is not None else "―" for x in r])
    return "\n".join("|"+"|".join(r)+"|" for r in lines)


def frac(n,d):
    return f"{n}/{d} ({n/d:.1%})" if d else "0/0 (―)"


def main():
    s=read(RESULT/"summary.json")
    scores=s["scores"]
    text=["# Phase 2.12　比較測定表","[研究記録に戻る](README.md)　E0は均等抽出。E1・E2は終盤10%・20%目標の層化抽出。E3・E4は適応型2倍・4倍。P1はPER α=0.6。手数は万手単位。各Bestは検証のみで選択した。"]
    label=lambda r:r if r=="Best" else r//10000
    for ds,title in [("independent","新規独立"),("formal","正式")]:
        for kind in "LS":
            rows=[x for x in scores if x["dataset"]==ds and x["kind"]==kind]
            all_rows=[x for x in rows if x["run"]=="all"]
            def seeds(x):
                return [z["mean_score"] for z in rows if z["architecture"]==x["architecture"] and
                        z["role"]==x["role"] and z["run"]!="all"]
            text.extend(["## "+title+kind,
                table("方式 時点 S1 S2 S3 平均点 seed間SD 中央値 最高 撃破数 秒 撃破/分",
                    ([x["architecture"][3:],label(x["role"]),*seeds(x),*[x[k] for k in
                      ("mean_score","seed_sd","median","max_score","kills","seconds","kills_per_min")]] for x in all_rows)),
                table("方式 時点 第1面 第2面 第3面 ノーミス",
                    ([x["architecture"][3:],label(x["role"]),*[frac(x[k],x["n"]) for k in
                      ("n_clear1","n_clear2","n_clear3","perfect_count")]] for x in all_rows))])
    def focus(k):
        return [x for x in s[k] if x["dataset"]=="independent" and x["kind"]=="L" and
                x["role"] in (LIMIT,"Best") and x["run"]=="all"]
    text.extend(["## 独立Lの撃破到達と条件付き突破",
         table("撃破数 E0末 E0Best E1末 E1Best E2末 E2Best E3末 E3Best E4末 E4Best P1末 P1Best",
               ([f"{a}→{b}" if a else b,*[frac(v["count"],v["n"]) for v in focus("reach") if v["start"]==a and v["end"]==b]]
                for a,b in dict.fromkeys((v["start"],v["end"]) for v in focus("reach")))),
         "末はFinal。全時点・全seedの分子と分母は [reach.csv](reach.csv) に保存。母数0では割合を定義しない。",
         "## 独立Lの行動と得点","射撃は指示。発射、命中、被弾はフレーム診断による推定。初被弾は候補を観測した試合だけの平均。撃破同時点は残敵数減少時の生得点。",
         table("方式 時点 射撃率 発射数 命中率 初被弾秒 件数 端滞在 撃破同時点 その他点",
           ([x["architecture"][3:],label(x["role"]),f'{x["fire"]:.1%}',x["launches"],f'{x["accuracy"]:.1%}',
             x["first_hit_s"],x["first_hit_n"],f'{x["edge"]:.1%}',x["kill_points"],x["other_points"]] for x in focus("scores"))),
         "## 検証の成長と安定性","最大低下は過去最高から後の最も低い検証点までの差。回復は谷から元の水準までの手数。SDは400〜500万手の11時点。",
         table("ラン Best時点 検証Best Final 低下 正規化AUC 終盤SD 最大低下 山→谷 回復",
           ([x["run"],label(x["best_step"]),*[x[k] for k in ("best","final","loss_from_best","normalized_auc","late_sd","max_drop")],
             f'{label(x["before"])}→{label(x["after"])}',label(x["recovery_steps"]) if x["recovered"] else "未回復"]
            for x in s["stability"] if x["run"]!="all")),
         "100万手区間の検証平均と標準偏差。各区間は3ラン平均曲線の10点を使用。",
         table("方式 0〜100 100〜200 200〜300 300〜400 400〜500",
           ([c,*[f'{x["mean"]:.2f} ± {x["sd"]:.2f}' for x in s["blocks"] if x["run"]=="all" and x["architecture"][3:]==c]] for c in TARGET)),
         "## 独立Lの価値推定",
         table("方式 時点 平均選択Q 平均割引収益 差 MAE RMSE 相関",
           ([x["architecture"][3:],label(x["role"]),*[x[k] for k in ("q","mc","bias","mae","rmse","correlation")]] for x in focus("values")))])
    grad=[]
    for code in TARGET:
        for end in MILLIONS:
            block=[r for r in s["learning"] if r["architecture"][3:]==code and end-1000000<r["step"]<=end]
            def average(k):
                if block[0][k] is None:
                    return "―"
                return f'{sum(r[k]*r["updates"] for r in block)/sum(r["updates"] for r in block):.6f}'
            grad.append([code,label(end),average("td"),average("raw_loss"),average("weighted_loss"),
                         average("raw_grad"),average("grad_pre"),average("grad_post"),average("delta_norm"),
                         average("weight_norm"),average("relative"),frac(sum(x["clipped"] for x in block),sum(x["updates"] for x in block))])
    text.extend(["## 更新バッチの計測", "区間末までの100万手。TDは全更新の平均絶対誤差。補正前後の損失・勾配は250更新間隔の同一バッチ。前後勾配はクリップ前、適用勾配はクリップ後。E0〜E4は補正なし。旧P1の補正前勾配は未測定。実更新はAdam後の差のL2ノルム。",
         table("方式 末 TD 損失前 損失後 勾配前 勾配後 適用勾配 実更新 重み 相対更新 クリップ",grad)])
    (RESULT/"details.md").write_text("\n\n".join(text)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
