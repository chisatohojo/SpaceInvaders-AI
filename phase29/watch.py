"""Windows player. python -m phase29.watch [replay.json | model.npz]"""
import argparse
from pathlib import Path
import time
from .playback import Playback
from .render import Canvas,pg,SIZE
from . import RESULT,WORK
from phase25.gui import viewer_lock


def pick(model):
    import tkinter as tk
    from tkinter.filedialog import askopenfilename
    root=tk.Tk()
    root.withdraw()
    try:
        return askopenfilename(parent=root,title="モデル選択" if model else "リプレイ選択",
            initialdir=str(Path("research").resolve()),filetypes=[("Phase 2.7–2.15","*.npz" if model else "*.json")])
    finally:
        root.destroy()


def default(latest=False,alpha=False):
    if alpha:
        from phase210 import RESULT as sweep
        choices=[sweep/"replays"/f"{s}.json" for s in ("P2_cleared","P3_cleared","formal_highest")]
        for p in choices:
            if p.exists():
                return p
        files=list(sweep.glob("M1-P*-S*/*.npz"))
        if files:
            return max(files,key=lambda f:f.stat().st_mtime)
    p=RESULT/"replays/formal_highest.json"
    if latest and p.exists():
        return p
    if latest:
        files=list(RESULT.glob("M1-P1-S*/*.npz"))
        if files:
            return max(files,key=lambda f:f.stat().st_mtime)
    return Path("research/phase28/replays/formal_perfect.json")


def play(path,seed=None,seconds=None,shot=None,frame_number=None):
    t=Playback(path,seed)
    pg.display.init()
    pg.display.set_caption("SpaceInvaders-AI    /    ニューラルネットワーク観戦")
    width,height=pg.display.get_desktop_sizes()[0]
    factor=min(1,width*.9/1920,height*.87/1080)
    size=(int(1920*factor),int(1080*factor))
    window=pg.display.set_mode(size,pg.RESIZABLE)
    c=Canvas()
    c.panel=t.formation_view
    speeds=[.1,.25,.5,1.,2.,4.]
    speed=1.
    paused=full=loop=scrub=False
    start=then=time.perf_counter()
    clock=pg.time.Clock()
    pos=float(frame_number or 1)
    paused=frame_number is not None
    shown=0
    while True:
        now=time.perf_counter()
        if seconds and now-start>=seconds:
            break
        if not paused:
            pos+=min(.15,now-then)*60*speed
        then=now
        rect=pg.Rect((0,0),SIZE).fit(window.get_rect())
        for e in pg.event.get():
            if e.type==pg.QUIT:
                return
            if e.type==pg.KEYDOWN:
                k=e.key
                if k==pg.K_ESCAPE:
                    return
                if k==pg.K_SPACE:
                    if pos>=t.frames:
                        pos=1
                    paused=not paused
                if k in (pg.K_RIGHT,pg.K_LEFT,pg.K_d):
                    paused=True
                    pos=4*(t.index+1)+1 if k==pg.K_d else t.frame+(1 if k==pg.K_RIGHT else -1)
                if pg.K_1<=k<=pg.K_6:
                    speed=speeds[k-pg.K_1]
                if k==pg.K_l:
                    loop=not loop
                jump={pg.K_F1:"6",pg.K_F2:"3",pg.K_F3:"1",pg.K_F4:"hit",pg.K_F5:"stage",
                      pg.K_F6:"s2_6",pg.K_F7:"s2_3",pg.K_F8:"s2_1",pg.K_F9:"last",pg.K_F10:"over",
                      pg.K_F11:"loss",pg.K_LEFTBRACKET:"last_hit",pg.K_RIGHTBRACKET:"last_loss"}.get(k)
                if jump and jump in t.jumps():
                    pos=t.jumps()[jump]
                    paused=True
                    c.help=False
                if getattr(t,"study215",False):
                    from phase215.viewer import handle
                    changed=handle(t,k)
                    if changed:
                        t,pos=changed
                        paused=True
                        c.help=False
                        then=time.perf_counter()
                if k==pg.K_p:
                    c.panel=not c.panel
                    c.graph=True
                if k==pg.K_u:
                    c.extra=not c.extra
                if k in (pg.K_COMMA,pg.K_PERIOD) and "rebase" in t.jumps():
                    paused=c.panel=c.graph=True
                    c.help=c.only=False
                    if k==pg.K_PERIOD:
                        pos=next((f for f in t.changes if f>t.frame),t.changes[0])
                    else:
                        pos=next((f for f in reversed(t.changes) if f<=t.frame),t.changes[-1])-1
                if k==pg.K_e:
                    c.edge_info=not c.edge_info
                if k==pg.K_f:
                    full=not full
                    window=pg.display.set_mode((0,0) if full else size,pg.FULLSCREEN if full else pg.RESIZABLE)
                    rect=pg.Rect((0,0),SIZE).fit(window.get_rect())
                if k in (pg.K_a,pg.K_b,pg.K_c):
                    c.density=k-pg.K_a
                    c.zoom=[1,2,6][c.density]
                    c.shift=0
                for code,name in [(pg.K_n,"only"),(pg.K_t,"graph"),(pg.K_i,"numbers"),(pg.K_h,"help")]:
                    if k==code:
                        setattr(c,name,not getattr(c,name))
                if k in (pg.K_UP,pg.K_DOWN):
                    c.count=max(1,min(64,c.count+(1 if k==pg.K_UP else -1)))
                if k in (pg.K_EQUALS,pg.K_PLUS,pg.K_SEMICOLON,pg.K_MINUS,pg.K_KP_PLUS,pg.K_KP_MINUS):
                    c.glow=max(0,min(3,c.glow+(-.25 if k in (pg.K_MINUS,pg.K_KP_MINUS) else .25)))
                if k in (pg.K_z,pg.K_x):
                    c.split=max(.39,min(.61,c.split+(.02 if k==pg.K_x else -.02)))
                if k in (pg.K_j,pg.K_k):
                    c.chart=max(128,min(242,c.chart+(16 if k==pg.K_k else -16)))
                if k in (pg.K_g,pg.K_r,pg.K_m):
                    file=t.model if k==pg.K_g else pick(k==pg.K_m)
                    if file:
                        try:
                            t=Playback(file)
                            c.panel=t.formation_view
                            pos=1
                            paused=False
                        except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError) as ex:
                            from tkinter.messagebox import showerror
                            showerror("再生できません",str(ex))
                    then=time.perf_counter()
            if e.type==pg.MOUSEWHEEL:
                old=c.zoom
                c.zoom=min(50,max(1,c.zoom*1.3**e.y))
                c.shift=(c.shift+180)*c.zoom/old-180
            if e.type==pg.MOUSEBUTTONDOWN and e.button==1:
                scrub=abs((e.pos[1]-rect.top)*1080/rect.h-1016)<23
            if e.type==pg.MOUSEBUTTONUP:
                scrub=False
            if e.type in (pg.MOUSEBUTTONDOWN,pg.MOUSEMOTION) and scrub:
                pos=t.frames*((e.pos[0]-rect.left)*1920/rect.w-34)/1852
            elif e.type==pg.MOUSEMOTION and e.buttons[0]:
                c.shift-=e.rel[1]*1080/rect.h
        if pos>=t.frames:
            if loop and not paused:
                pos=1
            else:
                paused=True
        pos=min(t.frames,max(1,pos))
        t.seek(pos)
        frame=c.draw(t,speed,paused,loop)
        if c.help and getattr(t,"study215",False):
            c.rect(180,877,1560,96,"#152f46")
            c.text("2.15    V  次の学習seed     O  方式     Y  Best・Final     Q  突破     W  敵出現     S  初操作     H  ヘルプ",220,886,24)
            c.text("7  移行被弾候補     8  72体     9  73体（第3面初撃破）     0  80体     同じキーで次へ",220,928,24)
        window.fill("black")
        window.blit(pg.transform.scale(frame,rect.size),rect)
        pg.display.flip()
        shown+=1
        clock.tick_busy_loop(60)
    elapsed=time.perf_counter()-start
    if shot:
        pg.image.save(window,str(shot))
    print(dict(driver=pg.display.get_driver(),window=window.get_size(),fps=shown/elapsed,frame=t.frame,score=t.score))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("path",type=Path,nargs="?")
    parser.add_argument("--latest",action="store_true")
    parser.add_argument("--formation",action="store_true")
    parser.add_argument("--penalty",action="store_true")
    parser.add_argument("--adaptive",action="store_true")
    parser.add_argument("--strata",action="store_true")
    parser.add_argument("--alpha",action="store_true")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--seconds",type=float)
    parser.add_argument("--shot",type=Path)
    parser.add_argument("--frame",type=int,help="Start paused at this 1-based frame")
    args=parser.parse_args()
    lock=viewer_lock(WORK/"viewer.lock")
    if lock is not None:
        try:
            if args.formation and not args.path:
                args.path=Path("research/phase214/replays/formation.json")
            if args.penalty and not args.path:
                args.path=Path("research/phase213/replays/follow_deepest.json")
            if args.adaptive and not args.path:
                choices=[Path("research/phase212/replays")/(k+".json") for k in
                         ("E4_long_edge","E3_long_edge","E4_cleared","E3_cleared")]
                args.path=next((f for f in choices if f.exists()),Path("research/phase210/replays/matched_P1.json"))
            play(args.path or ("research/phase210/replays/matched_P1.json" if args.strata else default(args.latest,args.alpha)),args.seed,args.seconds,args.shot,args.frame)
        finally:
            pg.quit()
            lock.close()


if __name__=="__main__":
    main()
