"""Study controls for the original network viewer and a labelled, synced comparison."""
from pathlib import Path
import argparse
import time
from phase20.common import read
from phase29.playback import Playback
from phase29.render import Canvas,pg,BG,CARD,ROSE,WHITE,SUB,MINT,GOLD,BLUE,SIZE
from phase25.gui import viewer_lock
from . import RESULT,WORK,ALL,RUNS,model,condition,LIMIT,spec
from .counter import filename,NAMES
from .transition import markers


def describe(t,d):
    t.study215=True
    t.run=d.get("model",t.model.parent.name if t.model else "")
    t.jumps215=d.get("jumps")
    t.role=d.get("role")
    t.formation_view=True
    if t.run not in ALL and t.run not in ("O1-S0","O4-X-S0"):
        raise ValueError(t.run)
    if t.model:
        if (t.run in ALL and t.training_seed!=ALL[t.run]) or t.observation!=condition(t.run) or (
                d and d.get("input_spec")!=spec(t.observation)):
            raise ValueError("Mismatched training seed or feature spec")
        c=read(RESULT/t.run/"curve.json")
        if c:
            t.curve=[(v["step"],v["score"]) for v in c]
    source="追加" if t.run in RUNS else "既存"
    t.method=f"{source}  {t.run}   {t.role or ''}    V 学習seed    O 方式    H 操作"
    if not t.net:
        t.method=f"{source}  {t.run}    探索あり・当時の重みなし"


def event_frames(t):
    if t.jumps215 is not None:
        return t.jumps215
    from agent import game
    e=game(t.seed,t.config.sticky,skip=1)
    r=e.getRAM().tolist()
    lives=e.lives()
    candidates=set()
    d={}
    clears=0
    for f in range(1,t.frames+1):
        e.act(t.codes[t.actions[(f-1)//4]])
        b,r=r,e.getRAM().tolist()
        if b[17] and not r[17]:
            d.setdefault("clear",[]).append(f)
            clears+=1
        if not b[17] and r[17]:
            d.setdefault("spawn",[]).append(f)
            control=((f+3)//4)*4+1
            if control<=t.frames:
                d.setdefault("control",[]).append(control)
        n=36*clears+(36-r[17] if r[17] else 0)
        if b[17]!=r[17] and n in (72,73,80):
            d.setdefault("k"+str(n),[]).append(f)
        _,rise,near=markers(b,r)
        if rise and near and not r[17]:
            candidates.add(f)
        if e.lives()<lives and f-128 in candidates:
            d.setdefault("transfer_hit",[]).append(f-128)
        lives=e.lives()
    t.jumps215=d
    return d


def handle(t,k):
    name={pg.K_q:"clear",pg.K_w:"spawn",pg.K_s:"control",pg.K_7:"transfer_hit",
          pg.K_8:"k72",pg.K_9:"k73",pg.K_0:"k80"}.get(k)
    if name:
        hits=event_frames(t).get(name,[])
        if hits:
            return t,next((f for f in hits if f>t.frame),hits[0])
    if k not in (pg.K_v,pg.K_o,pg.K_y) or not t.net:
        return
    m,i=condition(t.run),int(t.run[-1])
    if k==pg.K_o:
        m="O1" if m=="O4-X" else "O4-X"
    if k==pg.K_v:
        i=i%6+1
    run=f"{m}-S{i}"
    best=read(RESULT/"best.json",{})
    role=t.role
    if k==pg.K_y:
        role="Final" if t.role=="Best" else "Best"
    s=best.get(run) if role=="Best" else LIMIT if role=="Final" else t.step
    if s is None or not model(run,s).exists():
        return
    u=Playback(model(run,s),t.seed)
    u.role=role
    describe(u,dict(model=run,input_spec=spec(m),role=role))
    return u,min(t.frame,u.frames)


def paint(c,players,frame,paused,rate):
    c.screen.fill(BG)
    c.rect(24,16,1872,88,"#6f2048")
    c.text("参考実験・1手介入あり",54,27,43,WHITE,True)
    c.text("O4-X-S2   /   480万手     ゲームseed 54300533     F"+str(frame),1840,39,28,WHITE,True,1)
    for j,(t,d) in enumerate(players):
        x=24+j*948
        t.seek(frame)
        orig=d["comparison"]["split"]
        s=d["comparison"]
        r=t.ale.getRAM()
        actual=t.actions[1999]
        c.rect(x,125,924,800)
        c.text("介入なし   /   AI単独" if not j else "介入あり   /   "+NAMES[actual],x+24,141,32,MINT if not j else GOLD,True)
        c.text("終了・保持" if frame>=t.frames else f"F{t.frame}",x+900,149,24,SUB,True,1)
        image=pg.image.frombuffer(t.image.tobytes(),(160,210),"RGB")
        c.screen.blit(pg.transform.scale(image,(438,514)),(x+22,215))
        a=x+486
        c.text("第2,000手   元AI → 実行指示",a,204,24,BLUE,True)
        c.text(f'RIGHT  →  {NAMES[actual]}',a,246,29,GOLD if j else MINT,True)
        c.text("分岐時のQ値     差 "+format(orig["gap"],".7f"),a,310,21,SUB)
        for k,value in enumerate(orig["q"]):
            y=354+44*k
            color=GOLD if k==actual else WHITE
            c.text(NAMES[k],a,y,22,color,True)
            c.text(f"{value:.7f}",x+880,y,23,color,True,1)
        c.text(f"現在のAI   {NAMES[int(t.values['q'].argmax())]}",a,642,22,BLUE)
        c.text(f"実行指示    {NAMES[t.action]}",a,684,23,WHITE,True)
        c.text(f"自機 X {t.x}     敵弾候補  ({r[83]}, {r[81]})    ({r[84]}, {r[82]})",x+26,746,23,SUB)
        c.text(f"分岐直前 1,460点     現在 {t.score:,}点    {t.kills}体    残機 {t.ale.lives()}",x+26,799,25,WHITE,True)
        c.text(f'最終  {s["score"]:,}点    {s["kills"]}体    第{s["playable"]}面まで操作',x+26,854,26,GOLD if j else MINT,True)
    c.text(("停止" if paused else "再生")+f"   ×{rate:g}      Space 再生/停止    ← → 1F    D 1手    ↑ ↓ 速度    F 全画面    Esc 終了",40,947,25)
    c.text("0〜5 介入指示切替    Home 冒頭    R 分岐直前    Q 第2面突破    W 出現    S 初操作    7 被弾候補    8/9/End 72/73/80体",40,1003,23,SUB)
    return c.screen


def compare(args):
    def load(i):
        path=filename(i)
        return Playback(path,comparison=True),read(path)
    players=[load(None),load(args.action)]
    pg.display.init()
    pg.display.set_caption("SpaceInvaders-AI  /  参考実験・1手介入あり")
    w,h=pg.display.get_desktop_sizes()[0]
    z=min(1,w*.92/1920,h*.9/1080)
    size=(int(1920*z),int(1080*z))
    window=pg.display.set_mode(size,pg.RESIZABLE)
    c=Canvas()
    start=then=time.perf_counter()
    pos=args.frame or 7860
    pause=bool(args.frame)
    full=False
    rate=.5
    clock=pg.time.Clock()
    while True:
        now=time.perf_counter()
        if args.seconds and now-start>=args.seconds:
            break
        end=max(t.frames for t,d in players)
        if not pause:
            pos+=min(.1,now-then)*60*rate
        then=now
        for e in pg.event.get():
            if e.type==pg.QUIT:
                return
            if e.type!=pg.KEYDOWN:
                continue
            k=e.key
            if k==pg.K_ESCAPE:
                return
            if k==pg.K_SPACE:
                if pos>=end:
                    pos=7860
                pause=not pause
            if pg.K_0<=k<=pg.K_5:
                players[1]=load(k-pg.K_0)
                pos,pause=7997,True
            if k==pg.K_f:
                full=not full
                window=pg.display.set_mode((0,0) if full else size,pg.FULLSCREEN if full else pg.RESIZABLE)
            if k in (pg.K_UP,pg.K_DOWN):
                rate=min(4,max(.125,rate*(2 if k==pg.K_UP else .5)))
            dest={pg.K_LEFT:int(pos)-1,pg.K_RIGHT:int(pos)+1,pg.K_d:4*((int(pos)-1)//4+1)+1,
                  pg.K_HOME:1,pg.K_r:7996,pg.K_7:8005,pg.K_8:7994,pg.K_q:7994,
                  pg.K_w:players[1][1]["comparison"]["transitions"][1]["B"]}.get(k)
            if players[1][0].frames>8133:
                dest={pg.K_9:8284,pg.K_END:8518,pg.K_s:8093}.get(k,dest)
            if dest is not None:
                pause,pos=True,dest
        pos=max(1,min(pos,end))
        if pos==end:
            pause=True
        panel=paint(c,players,int(pos),pause,rate)
        rect=panel.get_rect().fit(window.get_rect())
        window.fill("black")
        window.blit(pg.transform.smoothscale(panel,rect.size),rect)
        pg.display.flip()
        clock.tick(60)
    if args.shot:
        pg.image.save(window,str(args.shot))
    print(pg.display.get_driver(),window.get_size(),int(pos))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("path",nargs="?",type=Path)
    ap.add_argument("--compare",action="store_true")
    ap.add_argument("--action",type=int,choices=range(6),default=0)
    ap.add_argument("--seed",type=int)
    ap.add_argument("--seconds",type=float)
    ap.add_argument("--frame",type=int)
    ap.add_argument("--shot",type=Path)
    args=ap.parse_args()
    lock=viewer_lock(WORK/"viewer.lock")
    if lock:
        try:
            if args.compare:
                compare(args)
            else:
                from phase29.watch import play
                default=RESULT/"replays/showcase.json"
                play(args.path or (default if default.exists() else filename(None)),args.seed,args.seconds,args.shot,args.frame)
        finally:
            pg.quit()
            lock.close()


if __name__=="__main__":
    main()
