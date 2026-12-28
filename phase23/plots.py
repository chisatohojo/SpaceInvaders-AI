from phase20.plot import graph
from phase22.plots import bars
from phase22.td import EDGES
from . import RESULT

SERIES={"L0":("#315d9c","6 4"),"L1":("#007b64",""),"L2":("#c04613","")}


def plots(groups,avg,hist,thresholds,root=RESULT,palette=SERIES):
    series={k:v for k,v in palette.items() if any(r["loss_id"]==k for r in groups)}
    bars([dict(r,condition=r["loss_id"]) for r in groups],root,series,
         "各ランの試合数　正式 S 100 / L 30　　独立 S 100 / L 100　　得点はゲームの生得点")
    graph(root/"learning.svg",avg,"検証20試合、学習seed平均　／　横軸は累計学習手数",[
         ("mean_score","平均スコア",False),("kills","撃破数",False),
         ("sd","学習seed間の得点標準偏差",False),("fire","射撃指示率",True)],series)
    graph(root/"values.svg",avg,"検証時の価値推定　／　モデル自身の方策、各手を等重みで集計",[
         ("q","平均最大Q値",False),("mc","実測割引収益",False),("bias","平均符号付き誤差（Q − 収益）",False),
         ("mae","平均絶対誤差",False),("rmse","RMSE",False),("correlation","Pearson相関",False)],series)
    data=[dict(run=r["loss_id"],step=r["end"],**{k:r["rate"] if r["dataset"]==k else None
          for k in ("formal","independent")}) for r in thresholds if r["role"]=="Final" and not r["start"]]
    graph(root/"reach.svg",data,"100万手・評価S　／　横軸は撃破数",[
         ("formal","正式評価の到達率",True),("independent","独立評価の到達率",True)],series,
          {r["step"]:str(r["step"]) for r in data})
    d=[dict(run=r["run"],step=r["step"],**{k:r["rate"] if r["group"]==k else None
       for k in ("all","regular","bonus","zero")}) for r in hist if r["field"]=="histogram"]
    graph(root/"td.svg",d,"学習中の絶対TD誤差　／　横軸は階級下限、等間隔表示、最後は128以上",[
         ("all","全標本",True),("zero","得点なし",True),("regular","5〜30点",True),
         ("bonus","200点",True)],series,dict(enumerate(map(str,EDGES))))
