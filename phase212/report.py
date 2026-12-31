"""Japanese summary tables for sampling and edge diagnostics."""
from statistics import mean
from phase20.common import read,save
from phase20.analysis import table
from phase20.plot import graph
from . import RESULT,TARGET
from .tables import table as md
from .analysis import SERIES


def pct(v):
    return "―" if v is None else f"{v:.2%}"


def replay_tables():
    rows=read(RESULT/"strata.json")
    lifetime=read(RESULT/"lifetime.json")
    totals=read(RESULT/"sampling.json")
    lines=["# 経験の抽出と再利用","[実験の要約](README.md) ・ [在庫と抽出の推移](strata.svg)",
        "1ランの抽出は39,920,000枠。登録は確定した3-step経験と短縮経験の合計。更新在庫は各バッチ直前の在庫比率平均、最終在庫は500万手時点。倍率の分子は実測抽出率。目標はE1・E2の設定値、E3・E4の全更新平均。上限率は適応型で自然比率10%未満かつ倍率適用後が10%以上となる頻度。在庫10%以上の全体均等への復帰は全ランで0回。",
        md("ラン 終盤登録 最終在庫 更新在庫 目標 抽出率 登録比倍率 在庫比倍率 0件率 上限率",(
            [b["run"],x["registered"],pct(x["stock"]),pct(x["exposure"]),pct(b["goal"]),pct(x["share"]),
             x["vs_registered"],x["vs_exposure"],pct(b["zero"]),pct(b["cap_rate"])]
            for b in totals for x in rows if x["run"]==b["run"] and x["stage"]=="all" and x["group"]=="late")),
        "## 終盤経験の再利用分布","中央値は通常の標本中央値、90・95・99%点は経験数×比率の切り上げ順位。上位1%は総抽出に占める上位1%の経験の占有率。HHIは経験別の実測抽出シェアの二乗和で母数にも依存する。最終在庫分は打ち切りを含む。"]
    for data,state,title in [(rows,None,"登録全体"),(lifetime,"retired","退役済み"),(lifetime,"active","最終在庫")]:
        lines.extend(["### "+title,md("ラン 件数 平均 中央値 p90 p95 p99 最大 未使用率 上位1% HHI",
            ([x["run"],x.get("n",x.get("registered")),x["reuse"],x["p50"],x["p90"],x["p95"],x["p99"],
              x["maximum"],pct(x["unused_rate"]) if state else "退役表参照",pct(x["top1_share"]),f'{x["hhi"]:.6g}']
             for x in data if x["group"]=="late" and x["stage"]=="all" and x.get("state")==state))])
    lines.extend(["## 残敵数別の再利用","各方式3ランの抽出数÷登録数。同じ層の中で敵数別に重みは変えていない。"])
    by_left=[]
    for k in ("E1","E2","E3","E4"):
        for left in range(6,0,-1):
            r=[v for v in rows if k in v["run"] and v["stage"]=="all" and v["group"]==str(left)]
            n=sum(v["registered"] for v in r)
            h=sum(v["sampled"] for v in r)
            by_left.append([k,left,n,h,h/n if n else None,max(v["maximum"] or 0 for v in r)])
    lines.append(md("方式 残敵 登録 抽出 平均再利用 最大再利用",by_left))
    lines.extend(["## 在庫が1%未満の更新","在庫ゼロを除いた更新が対象。HHIは全更新の条件付き周辺抽出確率の集中度を平均。各層内の確率を使い p²/L + (1−p)²/(N−L) で計算。全体均等時は1/N。過去の固定方式の同じバッチ別統計は未測定。",
        md("ラン 対象バッチ 実効倍率 全期間の平均HHI",([x["run"],x["rare_batches"],x["rare_lift"],f'{x["expected_hhi"]:.7g}'] for x in totals if x["rare_batches"]))])
    (RESULT/"sampling.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


def edge_tables():
    data=read(RESULT/"edges.json")
    lines=["# 画面端での行動と区間の進行","[要約](README.md) ・ [検証・正式・独立・S+の全時点](edges.csv) ・ [長時間滞在例](edge_peaks.json)",
      "残敵36〜19、18〜7、6〜1を序・中・終とする。CSVのbandは順に1・2・3。0は面間で表から除外。行動の分母は判断直前にRAM[28]が左35・右117だった判断。左右滞在率の分母は該当区間の全判断。Q左は最大Q(左, 左射撃)、右と停止系もそれぞれの2行動で同様。差は位置に応じた外向き最大Qから内向き最大Qを引いた値。",
      "移動は各判断の終了時点で同じXかを比較。実際にALEが採用した行動は直接確認していない。sticky 0.25、発射、被弾後の操作不能を含み得る。除外後は敵弾近傍と被弾マーカーの成立から残機減少までの128フレームを除く感度分析。全操作不能時間を正確に識別するものではない。",
      "発射・撃破・被弾・地上到達はイベント発生直前のフレーム位置で集計。被弾・地上の分母は一度でも端にいた区間、分子はそれぞれ端で候補が1回以上の区間。外向き時間は端で外向きに決定し、同じ端にいたフレームの連続長。区間の境界で分割。離脱は端への進入と離脱の両方を同一区間で観測した例の平均で、再出現による座標変更も含む。単位は秒。"]
    for role in ("Final","Best"):
        part=[x for x in data if x["role"]==role and x["band"] and x["dataset"]=="plus" and x["clear"]=="all"]
        part.sort(key=lambda x:(x["band"],x["method"]))
        for x in part:
            x["run"]="M1-"+x["method"]
            x["step"]=x["band"]
        graph(RESULT/f"edge_{role}.svg",part,f"S+ 画面端の行動　{role}",
              [("outward_rate","端で外向きを選択した率",True),("edge_accuracy","端での推定命中率",True),
               ("outward_gap","外向きと内向きの最大Q差",False)],SERIES,{1:"序盤",2:"中盤",3:"終盤"})
        def make(header,keys):
            def display(x,k):
                return pct(x[k[1:]]) if k.startswith("%") else x[k]
            return md("区分 方式 "+header,([("序","中","終")[x["band"]-1],x["method"],*[display(x,k) for k in keys.split()]] for x in part))
        lines.extend(["## S+ 第1面 "+role,f"![端の行動](edge_{role}.svg)",
            make("左端 右端 左端外 右端外 外向 内向 除外後 外向射撃 外向静止 停止系静止",
                 "%left_rate %right_rate %outward_left %outward_right %outward_rate %inward_rate %unlocked_out_rate %fire_out %out_still %stop_still"),
            make("平均連続 最長 離脱 左Q 右Q 停止Q 差 発射 命中率 撃破 被弾候補 地上候補",
                 "out_mean_s out_max_s exit_mean_s q_left_avg q_right_avg q_stop_avg outward_gap launches %edge_accuracy kills %hit_rate %ground_rate"),
            "### 区間を進む時間","完了秒は次の残敵区分へ進んだ場合。未完秒はその区間で試合が終わった場合。",
            make("到達 完了 平均秒 完了秒 未完秒 全域命中率","segments progressed seconds finished_s unfinished_s %accuracy"),
            "### 面突破の成否別","S+は第1面終盤、独立Lは第2面以降。面ごとの成否で分類。第2面の成功例がない区分では失敗例だけを表示する。",
            md("評価 方式 面 区分 突破 区間数 端判断 外向率 内向率 命中率 平均秒",
             ([x["dataset"],x["method"],x["stage"],x["band"],x["clear"],x["segments"],x["edge"],pct(x["outward_rate"]),
               pct(x["inward_rate"]),pct(x["edge_accuracy"]),x["seconds"]] for x in data if x["clear"]!="all" and x["role"]==role and x["band"] and
              ((x["dataset"]=="plus" and x["band"]==3) or (x["dataset"]=="independent" and x["kind"]=="L" and x["stage"]>1))))])
    (RESULT/"edge.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    replay_tables()
    edge_tables()
