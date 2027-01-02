"""Phase 2.15 view of the shared read-only progress window."""
from datetime import datetime
from phase210.progress import JST


def draw(d,text,rect,fmt,bar,duration,eta,status):
    fg="#f1f6ff"
    card="#142439"
    blue="#80c1ff"
    mint="#54ebce"
    gold="#ffd47b"
    grey="#aec4de"
    red="#ff8092"
    def clock(k):
        if d.get(k) is None:
            return "推定中"
        return duration(d[k])
    def end(k):
        return eta(d,k) if d.get(k) is not None else "推定中"
    states=d["states"]
    text("SPACE INVADERS   /   2.15",24,12,18,mint,True)
    text(d["task"][:36],320,13,16,gold,True)
    text(datetime.now(JST).strftime("%m/%d  %H:%M:%S  JST"),996,13,15,grey,False,True)
    ratio=d["overall"]
    rect(22,48,976,115,card)
    text("全工程",40,60,16,fg,True)
    text(f"{ratio:.2%}",136,56,22,mint,True)
    text(f"完了 {list(states.values()).count('完了')} / 6 ラン",288,61,15,grey)
    text(f'今回 {d["total"]:,} / 30,000,000 手    累計 {d["cumulative"]:,} 手',980,60,16,fg,True,True)
    bar(40,96,940,ratio,1,mint)
    text("経過  "+clock("elapsed"),40,119)
    text("残り  "+clock("eta"),248,119)
    text("終了予定  "+end("eta"),453,119)
    text(status,980,119,15,mint if status in ("完了","実行中") else red,True,True)
    rect(22,174,976,120,card)
    analysis=d.get("analysis")
    done,n=(d["unit_done"],d["unit_total"]) if analysis else (d["step"],d.get("trial",5000000))
    text(d["run"],40,186,18,blue,True)
    text(d["method"]+"  "+fmt("width","d","入力")+"   "+fmt("parameters",",d","個")+"   seed "+fmt("seed","d"),208,188,15,grey)
    unit="件" if analysis else "手"
    text(f"{done:,} / {n:,} {unit}   {done/max(1,n):.2%}",980,186,17,fg,True,True)
    bar(40,222,940,done,n,blue)
    text("経過  "+clock("run_elapsed"),40,249)
    text("残り  "+clock("remaining"),248,249)
    text("終了予定  "+end("remaining"),453,249)
    text(fmt("speed",",.2f"," "+unit+"/秒"),980,249,16,blue,True,True)
    text("学習中の平均は直近100試合    /    面出現と実際の判断機会を区別",24,303,14,grey)
    if analysis:
        text(f'工程内の区分   {d["index"]+1} / {d["units"]}',995,303,14,mint,True,True)
    metrics=[("平均得点","mean_score",".1f"),("最高点","high",",.0f"),("平均撃破","kills",".2f"),
        ("最多撃破","max_kills","d"),("平均生存秒","survival",".2f"),("1面突破","first_count",",d"),
        ("2面突破","cleared2_count","d"),("3面操作","third","d"),("最高到達面","stage","d"),
        ("最高操作面","playable","d"),("探索率 ε","epsilon",".4f"),("Loss","loss",".4f"),
        ("平均 Q","q",".3f"),("平均 |TD|","mae",".3f"),("勾配clip率","clip_rate",".2%"),("1面突破率","clear",".2%")]
    for i,(title,key,form) in enumerate(metrics):
        x,y=22+123*(i%8),330+65*(i//8)
        rect(x,y,116,59,card)
        text(title,x+9,y+5,13,grey)
        text(fmt(key,form),x+9,y+25,16,fg,True)
    for i,(run,st) in enumerate(states.items()):
        x=22+i*164
        rect(x,467,156,57,card)
        text(run,x+11,471,15,fg,True)
        text(st,x+11,493,14,mint if st=="完了" else blue if st=="実行中" else grey if st=="待機中" else red,True)
    reserve=d.get("commit") is not None and d["commit"]<4096
    text("PC リソース     "+("コミット余裕 4 GiB 未満" if reserve else "メモリは MiB・ディスクは GiB"),24,535,14,red if reserve else grey,True)
    text(d.get("stop_reason",""),980,535,14,red,True,True)
    for i,(label,k,unit) in enumerate([("CPU全体","cpu","%"),("グループCPU","group_cpu","%"),
        ("グループRSS","rss",""),("空きRAM","available",""),("コミット余裕","commit",""),("空きディスク","disk",""),
        ("ページ読込/秒","page_reads",""),("ページ入力/秒","pages_in",""),("読込 MiB/秒","read_mb",""),
        ("書込 MiB/秒","write_mb",""),("CPU MHz","mhz",""),("CPU性能","perf","%")]):
        x,y=22+164*(i%6),563+66*(i//6)
        rect(x,y,156,59,card)
        text(label,x+11,y+4,13,grey)
        text(fmt(k,",.1f",unit),x+11,y+24,16,fg,True)
