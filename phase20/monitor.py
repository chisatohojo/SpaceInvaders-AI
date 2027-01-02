"""Read-only Japanese dashboard. No imports from the training entry point."""
import argparse
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
import time

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame as pg
from phase25 import STATUS as TEMPORAL_STATUS
from phase26 import STATUS as LR_STATUS
from .common import STATUS, O2_STATUS, REWARD_STATUS, LOSS_STATUS, GAMMA_STATUS, RUNS, STEPS, read

JST = timezone(timedelta(hours=9))
BG = "#0b1422"
PANEL = "#142439"
MUTED = "#adc2da"
TEXT = "#f4f8fc"
TEAL = "#50e8c5"
BLUE = "#78b9ff"
GOLD = "#ffc76b"
RED = "#ff8787"
SIZE = (1020, 720)


def duration(seconds):
    if seconds is None:
        return "―"
    h, rem = divmod(int(max(0,seconds)), 3600)
    return f"{h:02d}:{rem//60:02d}:{rem%60:02d}"


def eta(d, key):
    sec = d.get(key)
    if sec is None or d.get("state") != "実行中":
        return "―"
    return datetime.fromtimestamp(d["updated"]+sec,JST).strftime("%m/%d %H:%M:%S")


def display(d, surface, fonts):
    surface.fill(BG)

    def rect(x,y,w,h,color,radius=8):
        pg.draw.rect(surface,color,(x,y,w,h),border_radius=radius)

    def text(s,x,y,size=15,color=TEXT,bold=False,right=False):
        key = (size,bold)
        if key not in fonts:
            font = "meiryob.ttc" if bold else "meiryo.ttc"
            path = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/font
            fonts[key] = pg.font.Font(str(path) if path.exists() else pg.font.match_font("yugothic"),size)
        label = fonts[key].render(str(s),True,color)
        surface.blit(label,(x-label.get_width() if right else x,y))

    def fmt(k, spec=",.0f", unit=""):
        return format(d[k],spec)+unit if d.get(k) is not None else "―"

    def progress(x,y,w,a,b,color):
        rect(x,y,w,9,"#283f57",5)
        if b and a:
            rect(x,y,max(1, int(w*min(a/b,1))),9,color,5)

    states = d.get("states",dict.fromkeys(RUNS,"待機中"))
    status = d.get("state","待機中")
    stale = status=="実行中" and time.time()-d.get("updated",0)>25
    if stale:
        status = "更新停止"
    if d.get("phase")=="2.15":
        from phase215.panel import draw
        return draw(d,text,rect,fmt,progress,duration,eta,status)
    run = d.get("run","")
    total = d.get("total",0)
    step = d.get("step",0)
    completed = list(states.values()).count("完了")
    review = d.get("review",False)
    analysis = d.get("analysis",False)
    fraction = d.get("unit_done",0)/(d.get("unit_total") or 1)
    if not analysis and states.get(run)=="完了":
        fraction=1
    count=len(states)
    formation=d.get("phase")=="2.14"
    penalty=d.get("phase")=="2.13" or formation
    adaptive=d.get("phase")=="2.12"
    strata=d.get("phase")=="2.11" or adaptive
    sweep=d.get("phase")=="2.10" or strata
    per=d.get("phase")=="2.9" or sweep
    duel=d.get("phase")=="2.8" or per or penalty
    long_run=d.get("phase")=="2.7" or duel
    overall = min(1,(completed+(fraction if states.get(run)!="完了" else 0))/count) if review else total/(count*STEPS)
    individual = fraction if review else step/STEPS
    if long_run:
        overall=total/(count*4000000)
        individual=max(0,step-1000000)/4000000
    if duel:
        overall=total/(count*5000000)
        individual=step/5000000
    if analysis:
        individual=fraction
        overall=(d["index"]+fraction)/d["units"]
    if penalty and d.get("overall") is not None:
        overall=d["overall"]
    if penalty and d.get("trial"):
        individual=step/d["trial"]
        overall=(d["trial_index"]+individual)/3
    text("SPACE INVADERS   /   AI",25,14,19,TEAL,True)
    obs = "O2 構造化 264" if d.get("observation")=="O2" else "O1 RAM 128"
    if d.get("phase")=="2.2":
        obs+="   /   "+d["reward"]
    if d.get("phase")=="2.3":
        obs=d.get("loss_id","")+"  "+("MSE   βなし" if d.get("beta") is None else f'Smooth L1   β={d["beta"]:g}')
        if not d.get("loss_id"):
            obs="事後分析"
    if d.get("phase")=="2.4":
        obs="O1 A2 R0 L0  γ="+fmt("gamma",".3f")
    if d.get("phase")=="2.5":
        obs="RAM履歴 "+fmt("history_length")+"   /   "+fmt("n_step")+"-step"
    if d.get("phase")=="2.6":
        obs={"LR0":"LR0 固定","LR1":"LR1 固定","LR2":"LR2  後半Cosine"}.get(d.get("lr_id"),"比較・集計")
    if long_run:
        obs="LR1 固定  /  継続元 100万手"
    title=f"Phase 2.7    /    {obs}" if long_run else f"学習モニター    Phase {d.get('phase','2.0')}    /    {obs}"
    if duel:
        title="Phase 2.8    /    "+("M0  Double DQN" if run.startswith("M0") else "M1  Dueling Double DQN")
    if per:
        title="Phase 2.9    /    "+("Dueling DDQN ＋ PER" if "-P1-" in run else "PER 比較評価")
    if sweep:
        title="Phase 2.10   /   Dueling DDQN    α 比較"
    if strata:
        method={"E0":"均等抽出","E1":"層化再生 10%","E2":"層化再生 20%","P1":"PER α=0.6"}
        method.update(E3="適応型 2倍",E4="適応型 4倍")
        title=("Phase 2.12   /   " if adaptive else "Phase 2.11   /   ")+method.get(d.get("replay_id"),"終盤の層化再生")
    if penalty:
        title="Phase 2.13   /   均等抽出    残機減少 −"+fmt("life_penalty") + " 点/機"
    if formation:
        title="Phase 2.14    /    敵配置    "+d.get("method","")+"    "+fmt("width","d"," 入力")
    text(title,298 if long_run else 279,15,17,MUTED,True)
    text(datetime.now(JST).strftime("%Y/%m/%d   %H:%M:%S   JST"),995,17,14,MUTED,right=True)
    rect(24,53,972,135,PANEL)
    text("全体進捗",44,67,17,TEXT,True)
    text(f"{overall:.2%}",148,62,23,TEAL,True)
    text(f"{completed} / {count} ラン完了",295,70,14,MUTED)
    amount=f"学習済み {count*STEPS:,} 手" if review or analysis else f"{total:,}  /  {count*STEPS:,} 手"
    if long_run:
        amount=f"{total:,} / {count*5000000:,} 手" if duel else f"追加 {total:,} / 12,000,000 手"
    if penalty and analysis:
        amount=f'工程 {d["index"]+1} / {d["units"]}'
    elif penalty and d.get("trial"):
        amount=f'事前試験   {d["trial_index"]+1} / 3'
    text(amount,975,64,20,TEXT,True,True)
    progress(45,104,930,overall,1,TEAL)
    text("経過  "+duration(d.get("elapsed")),45,124)
    text("残り  "+duration(d.get("eta")),265,124)
    text(("学習終了予定  " if long_run and not analysis and not penalty else "終了予定  ")+eta(d,"eta"),500,124)
    text(status,975,124,15,RED if stale or status=="異常終了" else TEAL,True,True)
    warning=(sweep or penalty) and d.get("commit") is not None and d["commit"]<4096
    text(("警告 コミット残量4GiB未満   " if warning else "")+d.get("task","進捗ファイルを待っています"),45,153,15,RED if warning else GOLD,True)
    if d.get("unit_total"):
        text(f'{d.get("unit_done",0):,.0f} / {d["unit_total"]:,}  ({d.get("unit_done",0)/d["unit_total"]:.1%})',
             975,153,15,GOLD,True,True)
    rect(24,199,972,126,PANEL)
    method="Double DQN" if run.startswith(("D1","T")) else "DQN" if run.startswith("D0") else ""
    text(f"{run}   {method}",45,211,17,BLUE,True)
    text("シード  "+fmt("seed","d"),320,216,14,MUTED)
    text(f"{individual:.2%}",550 if review or analysis else 605,210,21,BLUE,True)
    amount="学習済み 1,000,000 手" if review else f"{step:,}  /  1,000,000 手"
    if long_run:
        amount=f"{step:,} / {d.get('trial',5000000):,} 手"
    if penalty and analysis:
        amount=f'{d["unit_done"]:,} / {d["unit_total"]:,} 件'
    text(amount,975,211,19,TEXT,True,True)
    progress(45,251,930,individual,1,BLUE)
    text("経過  "+duration(d.get("run_elapsed")),45,278)
    text("残り  "+duration(d.get("remaining")),265,278)
    text("終了予定  "+eta(d,"remaining"),500,278)
    text(fmt("speed",",.1f"," 件/秒" if penalty and analysis else " 手/秒"),975,276,17,BLUE,True,True)
    if formation:
        text("直近100試合平均    最高撃破 "+fmt("max_kills")+"   第2面突入 "+fmt("enter_count")+"回   第2面突破 "+fmt("cleared2_count")+
             "回    撃破/分 "+fmt("kpm",".2f")+"    勾配 "+fmt("grad_norm",".2f"),25,337,15,BLUE,True)
    elif penalty:
        text("直近100試合    生得点 "+fmt("mean_score",".1f")+"    学習報酬 "+fmt("mean_reward",".1f")+
             "    残機減少 "+fmt("losses",".2f")+"    撃破/分 "+fmt("kpm",".2f")+"    勾配 "+fmt("grad_norm",".2f"),25,337,15,BLUE,True)
    elif adaptive:
        text("終盤  設定 "+fmt("multiplier",".0f","倍")+"  在庫 "+fmt("late_count")+"件 "+fmt("stock",".2%")+
             "  目標 "+fmt("current_goal",".2%")+"  実測 "+fmt("observed",".2%")+"  実効 "+fmt("lift",".2f","倍")+
             "  再利用 平均 "+fmt("reuse",".1f")+" 最大 "+fmt("max_reuse")+"  0件 "+fmt("zero_rate",".1%")+
             "  勾配 "+fmt("grad_norm",".2f"),25,337,13,BLUE,True)
    elif strata:
        text("終盤  目標 "+fmt("late_target",".0%")+"   在庫 "+fmt("late_count")+"件 "+fmt("stock",".2%")+
             "   抽出 "+fmt("observed",".2%")+"   倍率 "+fmt("lift",".2f")+"   不足 "+fmt("shortage",".2%")+
             "   再利用 "+fmt("reuse",".1f")+"回    勾配 "+fmt("grad_norm",".2f"),25,337,14,BLUE,True)
    else:
        text("直近100試合   ESS "+fmt("effective",".2f") if sweep else "学習状況    /    平均・突破率は直近100試合",25,337,14,MUTED,True)
    if strata or penalty:
        pass
    elif per:
        text("勾配 "+fmt("grad_norm",".2f")+"    α "+fmt("alpha",".1f")+"    β "+fmt("per_beta",".4f")+
             "    優先度 平均 "+fmt("priority_mean",".3f")+"  最大 "+fmt("priority_max",".2f")+
             "    平均IS "+fmt("is_mean",".4f"),991,337,14,BLUE,True,True)
    elif duel:
        text("平均V  "+fmt("v",".3f")+"     Advantage SD  "+fmt("adv_sd",".3f")+
             "     勾配ノルム  "+fmt("grad_norm",".2f"),991,337,14,BLUE,True,True)
    elif long_run:
        text(f"今回の追加  {max(0,step-1000000):,} / 4,000,000 手",991,337,14,BLUE,True,True)
    metrics = [
        ("平均スコア",fmt("mean_score",",.1f")),("最高スコア",fmt("high")),
        ("平均撃破数",fmt("kills",".1f"," 体")),("平均生存時間",fmt("survival",".1f"," 秒")),
        ("第1面突破率",fmt("clear",".1%")),("最高到達面",fmt("stage",",.0f"," 面")),
        ("探索率  ε",fmt("epsilon",".4f")),("損失  Loss",fmt("loss",".4f")),
        ("平均 Q 値",fmt("q",".3f")),("勾配更新",fmt("updates"))]
    if d.get("phase") in ("2.2","2.3"):
        metrics[3]=("平均学習報酬",fmt("mean_reward",".2f"))
        metrics[5]=("平均 |TD誤差|",fmt("mae",".4f"))
        metrics[9]=("Huber 線形域",fmt("linear_rate",".2%"))
    if d.get("phase")=="2.3":
        metrics[3]=("平均勾配ノルム",fmt("grad_norm",".3f"))
        metrics[9]=("勾配クリップ率",fmt("clip_rate",".2%"))
    if d.get("phase") in ("2.4","2.5"):
        metrics[3]=("平均 |TD誤差|",fmt("mae",".4f"))
        metrics[9]=("勾配クリップ率",fmt("clip_rate",".2%"))
    if d.get("phase")=="2.6":
        metrics[3]=("平均 |TD誤差|",fmt("mae",".4f"))
        metrics[6]=("学習率",fmt("lr",".8f"))
        metrics[7]=("平均勾配ノルム",fmt("grad_norm",".3f"))
        metrics[9]=("勾配クリップ率",fmt("clip_rate",".2%"))
    if long_run:
        metrics[9:]=[("第2面突破率",fmt("clear2",".2%")),("学習率",fmt("lr",".5f")),
                     ("平均 |TD誤差|",fmt("mae",".4f")),("勾配クリップ率",fmt("clip_rate",".2%")),
                     ("コミット残量",fmt("commit",",.0f"," MiB"))]
    cols=7 if long_run else 5
    width=980//cols
    for i,(title,value) in enumerate(metrics):
        x,y=24+i%cols*width,365+i//cols*72
        rect(x,y,width-8,65,PANEL)
        text(title,x+15,y+6,13,MUTED)
        text(value,x+15,y+26,16 if long_run else 20,TEXT,True)
    text("ラン一覧",25,515,14,MUTED,True)
    if strata:
        text("平均は直近100試合     累計正式学習 "+fmt("cumulative",",.0f"," 手"),991,515,15,TEAL,True,True)
    elif formation:
        text("学習済み "+fmt("total")+"/30,000,000 手     累計正式学習 "+fmt("cumulative",",.0f"," 手"),991,515,15,TEAL,True,True)
    elif penalty:
        n=d.get("cumulative",180000000)
        event=d.get("milestone")
        txt=("2億手到達 "+event[:19].replace("T"," ")+" JST") if event else "2億手まで "+format(max(0,200000000-n),",")+" 手"
        text(f"累計正式学習 {n:,} 手      {txt}",991,515,15,TEAL,True,True)
    elif sweep:
        n=d.get("cumulative",90000000)
        event=d.get("milestone")
        txt=("1億手到達 "+event[:19].replace("T"," ")+" JST") if event else "1億手まで "+format(max(0,100000000-n),",")+" 手"
        text(f"累計正式学習 {n:,} 手      {txt}",991,515,15,TEAL,True,True)
    for i,(name,state) in enumerate(states.items()):
        width=978//count
        x=24+i*width
        rect(x,541,width-6,68,PANEL)
        if stale and name==run and state in ("学習中","評価中"):
            state="中断"
        color={"完了":TEAL,"学習中":BLUE,"評価中":GOLD,"中断":GOLD,"異常終了":RED}.get(state,MUTED)
        text(name,x+9,548,13 if count>6 else 15,TEXT,True)
        text(state,x+14,574,15,color,True)
    text("PC リソース",25,620,14,MUTED,True)
    for i,(name,value) in enumerate([
        ("CPU 使用率",fmt("cpu",".1f"," %")),("使用RAM",fmt("rss",",.0f"," MiB")),
        ("空きメモリ",fmt("available",",.0f"," MiB")),("ディスク空き",fmt("disk",".1f"," GiB"))]):
        x=24+i*245
        rect(x,645,237,54,PANEL)
        text(name,x+12,661,13,MUTED)
        text(value,x+224,659,16,TEXT,True,True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--shot",type=Path)
    p.add_argument("--seconds",type=float)
    p.add_argument("--status",type=Path)
    args=p.parse_args()
    from phase25.gui import viewer_lock
    lock=viewer_lock(args.status.with_suffix(".lock") if args.status else Path("outputs/monitor.lock"))
    if lock is None:
        return
    if args.seconds and args.shot:
        os.environ["SDL_VIDEODRIVER"]="dummy"
    pg.display.init()
    pg.font.init()
    screen=pg.display.set_mode(SIZE,0 if pg.display.get_driver()=="dummy" else pg.SCALED|pg.RESIZABLE)
    pg.display.set_caption("SpaceInvaders-AI   |   学習モニター")
    fonts={}
    start=time.monotonic()
    due=0
    clock=pg.time.Clock()
    data={}
    try:
        while True:
            for event in pg.event.get():
                if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
                    return
            now=time.monotonic()
            if now>=due:
                try:
                    path=args.status or max((STATUS,O2_STATUS,REWARD_STATUS,LOSS_STATUS,GAMMA_STATUS,TEMPORAL_STATUS,LR_STATUS,Path("outputs/phase27/progress.json"),Path("outputs/phase28/progress.json"),Path("outputs/phase29/progress.json"),Path("outputs/phase210/progress.json"),Path("outputs/phase211/progress.json"),Path("outputs/phase212/progress.json"),Path("outputs/phase213/progress.json"),Path("outputs/phase214/progress.json"),Path("outputs/phase215/progress.json")),key=lambda p:p.stat().st_mtime_ns if p.exists() else 0)
                    data=read(path,{})
                except (OSError,ValueError):
                    pass
                display(data,screen,fonts)
                pg.display.flip()
                if args.shot:
                    args.shot.parent.mkdir(exist_ok=True,parents=True)
                    pg.image.save(screen,str(args.shot))
                due=now+1
            if args.seconds and now-start>args.seconds:
                return
            clock.tick(10)
    finally:
        pg.quit()
        lock.close()


if __name__=="__main__":
    main()
