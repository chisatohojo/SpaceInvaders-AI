"""S+ on 1,000 shared game seeds. Keep the training replicates separate."""
from statistics import pstdev
import numpy as np
from phase20.analysis import table
from phase20.common import read,save
from . import TARGET,ALL,LIMIT,PLUS,RESULT,WORK
from .evaluate import play


def evaluate_plus(pool,p,index,units,run,best,review):
    jobs=[(run,"plus",s,"S",seed) for s in dict.fromkeys((LIMIT,best)) for seed in PLUS]
    p.stage(index,units,run,"追加評価 S+　各1,000試合",len(jobs))
    rows=p.batch(pool,play,jobs)
    p.stage(index+1,units,run,"再現性検証　S+ 行動列照合",len(jobs))
    if p.batch(pool,play,jobs)!=rows:
        raise RuntimeError("S+ mismatch")
    keys="step seed steps score kills clears perfect_first reason actions_sha256".split()
    out=[{k:r[k] for k in keys} for r in rows]
    path=RESULT/run/"plus.json"
    if review or path.exists():
        assert read(path)==out
    else:
        save(path,out)
    save(WORK/run/"plus_moves.json",[r["moves"] for r in rows])
    save(WORK/run/"plus_late.json",[g for g in rows if g["kills"]>=30])
    from .edge import plus_edge
    p.stage(index+2,units,run,"S+ 画面端の位置と行動指示を照合",len(jobs))
    save(WORK/run/"plus_edge.json",p.batch(pool,plus_edge,rows))
    return dict(plus_games=len(rows),plus_actions=sum(r["steps"] for r in rows))


def wilson(k,n):
    if not n:
        return None,None
    p=k/n
    z=1.95996398454
    center=p+z*z/(2*n)
    margin=z*(p*(1-p)/n+z*z/(4*n*n))**.5
    return max(0,(center-margin)/(1+z*z/n)),min(1,(center+margin)/(1+z*z/n))


def measures(part):
    kills=np.array([r["kills"] for r in part])
    full=np.ones(len(part),int)
    yield "clear",np.array([r["clears"] for r in part]),full
    yield "perfect",np.array([r["perfect_first"] for r in part]),full
    for a in (30,33,35):
        yield str(a),(kills>=a).astype(int),full
        yield f"{a}→36",(kills>=36).astype(int),(kills>=a).astype(int)


def summarize():
    from .tables import table as md
    rows=[]
    lines=["# S+　各モデル1,000試合","個別はWilson 95%区間。合計は3モデル固定で同一ゲームseedをまとめて再抽出した95%区間（2,000回、百分位法）。SDは個別比率の母標準偏差をポイント表示。条件付き率の分母0は欠測。各モデルを再学習した場合の信頼区間ではない。全モデルで0件の場合、再抽出だけでは上限を推定できないため合計の区間は表示しない。無傷は第1面ノーミス突破。"]
    idx=np.random.default_rng(211).integers(len(PLUS),size=(2000,len(PLUS)),dtype=np.int32)
    for code in TARGET:
        for role in ("Final","Best"):
            grouped={}
            panel=[]
            for run in ALL:
                if run[3:5]!=code:
                    continue
                step=LIMIT if role=="Final" else read(RESULT/run/"selection.json")["best"]
                games=[g for g in read(RESULT/run/"plus.json") if g["step"]==step]
                assert [g["seed"] for g in games]==list(PLUS)
                for key,x,y in measures(games):
                    a,b=int(x.sum()),int(y.sum())
                    low,high=wilson(a,b)
                    row=dict(method=code,role=role,run=run,step=step,metric=key,count=a,n=b,share=a/b if b else None,
                             low=low,high=high,model_sd=None)
                    grouped.setdefault(key,[]).append((x,y,row))
                    rows.append(row)
            for key,items in grouped.items():
                x,y,records=zip(*items)
                assert len(records)==3
                a,b=sum(x),sum(y)
                m,n=int(a.sum()),int(b.sum())
                ka,kb=a[idx].sum(1),b[idx].sum(1)
                ci=np.percentile(ka[kb>0]/kb[kb>0],[2.5,97.5]).tolist() if 0<m<n else [None,None]
                shares=[r["share"] for r in records if r["n"]]
                sd=pstdev(shares) if len(shares)==3 else None
                row=dict(method=code,role=role,run="all",step=None,metric=key,count=m,n=n,share=m/n if n else None,
                         low=ci[0],high=ci[1],model_sd=sd)
                rows.append(row)
                def cell(r):
                    if not r["n"]:
                        return "0/0 ―"
                    if r["low"] is None:
                        return f'{r["count"]}/{r["n"]} {100*r["share"]:.2f} [―]'
                    return f'{r["count"]}/{r["n"]} {100*r["share"]:.2f} [{100*r["low"]:.2f}, {100*r["high"]:.2f}]'
                panel.append([{"clear":"突破","perfect":"無傷"}.get(key,key),*map(cell,records),cell(row),100*sd if sd!=None else None])
            lines.extend([f"## {code} {role}　件数と率（%）",md("指標 S1 S2 S3 合計 SD",panel)])
    table("plus",rows,RESULT)
    save(RESULT/"plus.json",rows)
    (RESULT/"plus.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")
