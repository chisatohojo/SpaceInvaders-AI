"""Single 1080p canvas for playback and lossless frame stepping."""
from functools import lru_cache
from pathlib import Path
import os
import math
import numpy as np
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"]="1"
import pygame as pg

SIZE=(1920,1080)
BG="#080f1c"
CARD="#101e31"
GRID="#23384e"
WHITE="#eff7ff"
SUB="#a1b7cf"
MINT="#57f3cc"
ROSE="#ff719f"
GOLD="#ffce74"
BLUE="#7ebaff"
MOVES=["待機","射撃","左移動","右移動","左移動＋射撃","右移動＋射撃"]


@lru_cache(24)
def font(n,bold):
    path=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/("meiryob.ttc" if bold else "meiryo.ttc")
    return pg.font.Font(str(path) if path.exists() else pg.font.match_font("yugothic"),n)


@lru_cache(1024)
def label(s,n,c,b):
    return font(n,b).render(str(s),True,c)


def stamp(t):
    return f"{int(t//60):02d}:{int(t%60):02d}.{int(t*100)%100:02d}"


def tint(v,strength):
    rgb=(65,251,205) if v>=0 else (255,86,150)
    return tuple(int(a+(b-a)*min(1,strength)) for a,b in zip((20,33,50),rgb))


class Canvas:
    def __init__(self):
        pg.font.init()
        self.screen=pg.Surface(SIZE)
        self.density=0
        self.count=4
        self.glow=1.
        self.split=.53
        self.zoom=1
        self.shift=0
        self.graph=self.extra=True
        self.panel=False
        self.chart=162
        self.edge_info=True
        self.only=self.numbers=self.help=False

    def text(self,s,x,y,n=20,c=WHITE,bold=False,align=0):
        im=label(str(s),n,c,bold)
        self.screen.blit(im,(int(x-im.get_width()*align),int(y)))

    def rect(self,x,y,w,h,color=CARD,r=14):
        pg.draw.rect(self.screen,color,(int(x),int(y),int(w),int(h)),border_radius=r)

    def game(self,t,w,h):
        self.rect(32,86,w,h)
        frame=pg.image.frombuffer(t.image.tobytes(),(160,210),"RGB")
        box=frame.get_rect().fit(pg.Rect(49,103,w-303,h-34))
        self.screen.blit(pg.transform.scale(frame,box.size),box)
        x=box.right+(w+32-box.right)//2
        info=[("SCORE   /   得点",f"{t.score:,}",MINT),("撃破数    /    残敵",f"{t.kills}    /    {t.left}",WHITE),
              ("残機    /    ステージ",f"{t.ale.lives()}    /    {t.stage:02d}",WHITE),
              ("残敵数が変わってから",f"{(t.frame-t.since)/60:.2f} 秒",WHITE),("送信した指示",MOVES[t.action],GOLD),
              ("モデル学習手数",f"{t.step:,}" if t.step is not None else "記録なし",BLUE)]
        for i,(name,s,c) in enumerate(info):
            y=110+(h-28)*i//6
            self.text(name,x,y,18,SUB,True,.5)
            self.text(s,x,y+29,46 if not i else 28 if i==4 else 33,c,True,.5)
            if i<5:
                self.rect(x-98,y+(h-28)//6-13,196,1,GRID)

    def network(self,t,x,w,h):
        self.rect(x,86,w,h)
        if not t.net:
            self.text("学習中の行動記録",x+w//2,345,32,GOLD,True,.5)
            self.text("各時点の重みと探索判定は未保存です",x+w//2,422,22,SUB,False,.5)
            self.text("映像と送信した指示のみを再生します",x+w//2,466,22,WHITE,False,.5)
            return
        text=self.text
        text("DUELING  DDQN" if t.duel else "DOUBLE  DQN",x+22,101,23,WHITE,True)
        text(["簡易","詳細","全体"][self.density]+"   /   固定重み × 活性値",x+w-22,105,17,SUB,False,1)
        top=180
        bottom=h-202
        width=w-162
        left=x+72
        vals=t.values
        if t.duel:
            layout=dict(x=(0,0,1),h=(.245,0,1),z=(.51,0,.42),a=(.51,.54,1),
                        v=(.75,.15,.27),raw=(.75,.55,1),q=(1,.15,.91))
            for f,s in zip((0,.245,.51,.75,1),(f"入力 {len(vals['x'])}","共通 128","V  /  A  各64","V  /  A","合成 Q")):
                text(s,left+f*width,143,17,BLUE,True,.5)
        else:
            layout=dict(x=(0,0,1),h=(.34,0,1),z=(.68,0,1),q=(1,.08,.92))
            for f,s in zip((0,.34,.68,1),("入力 512","隠れ層 128","隠れ層 128","行動 Q")):
                text(s,left+f*width,143,17,BLUE,True,.5)
        height=(bottom-top)*self.zoom
        self.shift=max(0,min(self.shift,height-(bottom-top)))
        pos={}
        ids={}
        for k,(f,lo,hi) in layout.items():
            n=len(vals[k])
            m=([24,96,n] if k=="x" else [10,40,n] if t.duel and k in ("z","a") else [16,48,n])[self.density]
            ids[k]=np.sort(t.order[k][:m])
            if k=="x" and n==656:
                rank=t.order[k]
                extra=min(144,m//3) if self.extra else 0
                ids[k]=np.sort(np.r_[rank[rank<512][:m-extra],rank[rank>=512][:extra]])
            rows=(np.arange(len(ids[k]))+.5)/len(ids[k])
            pos[k]=[(int(left+f*width),int(top+height*(lo+r*(hi-lo))-self.shift)) for r in rows]
        self.screen.set_clip((x,top-10,w,bottom-top+24))
        draw=pg.draw
        for src,dst,weight in t.links:
            matrix=weight[np.ix_(ids[dst],ids[src])]*vals[src][ids[src]]
            count=min(self.count if dst!="q" or not t.duel else 6,len(ids[src]))
            indices=np.argsort(-abs(matrix),axis=1)[:,:count]
            scale=max(1e-8,float(abs(matrix).max()))
            for j,row in enumerate(indices.tolist()):
                bx,by=pos[dst][j]
                for i in row:
                    ax,ay=pos[src][i]
                    v=matrix[j,i]
                    if not v or min(ay,by)>bottom+12 or max(ay,by)<top-12:
                        continue
                    a=math.sqrt(abs(float(v))/scale)
                    draw.line(self.screen,tint(v,.07+.59*a),(ax,ay),(bx,by),1+int(a*2.25))
                    if self.glow and a>.24:
                        u=(t.frame/33+(i*13+j*7)/29)%1
                        p=(round(ax+(bx-ax)*u),round(ay+(by-ay)*u))
                        draw.circle(self.screen,tint(v,min(1,.33+a*self.glow)),p,1+round(2*a))
        for k,points in pos.items():
            for i,(px,py) in zip(ids[k],points):
                if py<top-8 or py>bottom+8:
                    continue
                value=vals[k][i]
                a=min(1,abs(float(value))/t.scales[k][i])
                if k in ("q","raw","v"):
                    radius=7+int(5*a)
                else:
                    gap=height*(layout[k][2]-layout[k][1])/len(points)
                    radius=max(1,int(min(10,gap*.42)*(.51+.49*a)))
                if a and self.glow and radius>=4:
                    for dr,factor in [(7,.12),(3,.26)]:
                        draw.circle(self.screen,tint(value,a*factor*self.glow),(px,py),radius+dr)
                draw.circle(self.screen,tint(value,.18+.82*a) if value else "#354252",(px,py),radius)
                if k=="x" and len(vals[k])==656:
                    draw.circle(self.screen,BLUE if i<512 else GOLD,(px,py),radius+2,1)
                if k=="q" and i==t.action:
                    draw.circle(self.screen,GOLD,(px,py),radius+6,2)
                if self.numbers:
                    s=f"{i}  {value:.2f}"
                    text(s,px-17 if k=="q" else px+14,py-11,14,WHITE,True,1 if k=="q" else 0)
        self.screen.set_clip(None)
        y=bottom+17
        text("＋ 正の寄与",x+24,y,16,MINT,True)
        text("− 負の寄与",x+150,y,16,ROSE,True)
        text("光点は演出",x+275,y,16,SUB)
        if len(vals["x"])==656:
            text("RAM",x+396,y,16,BLUE,True)
            text("配置" if self.extra else "配置 OFF",x+452,y,16,GOLD,True)
        if t.duel:
            text(f"V  {vals['v'][0]:+.3f}",x+w-22,y-4,22,WHITE,True,1)
        q=vals["q"]
        gap=np.sort(q)[-2:]
        y+=37
        text(f"上位差  {gap[1]-gap[0]:.4f}",x+22,y,16,BLUE,True)
        text("相対表示   最小 → 最大",x+218,y,16,SUB)
        if t.duel:
            text("中心化 A",x+w-177,y,16,SUB,True,1)
        text("Q 値",x+w-36,y,16,SUB,True,1)
        for i,v in enumerate(q):
            unit=(v-q.min())/max(float(np.ptp(q)),1e-9)
            key=i==int(q.argmax())
            y+=29
            col=GOLD if key else WHITE
            if key:
                self.rect(x+12,y-1,w-24,29,"#373229",5)
            text(("▶  " if key else "    ")+MOVES[i],x+22,y-1,18,col,True)
            width=w-(530 if t.duel else 395)
            self.rect(x+218,y+10,width,8,GRID,4)
            self.rect(x+218,y+10,max(2,width*unit),8,GOLD if key else BLUE,4)
            if t.duel:
                a=vals["raw"][i]-vals["raw"].mean()
                text(f"{a:+.4f}",x+w-177,y-2,19,MINT if a>=0 else ROSE,True,1)
            text(f"{v:.4f}",x+w-36,y-2,19,col,True,1)

    def formation(self,t,y):
        from phase214.features import extra,BITS
        self.rect(32,y,1856,self.chart)
        r=t.ram[t.index]
        now=t.ale.getRAM()
        method=t.observation
        title={"O1":"O1   /   事後解析の参考図","O4-B":"O4-B   /   生存ビット入力","O4-X":"O4-X   /   X入力 × 255"}[method]
        self.text(title,55,y+10,21,MINT,True)
        self.text(f"ゲーム seed   {t.seed}",55,y+51,17,SUB)
        self.text("，変更直前     ．変更直後",55,y+84,17,GOLD)
        self.text("緑  生存     青  敵X     黄  自機",55,y+117,15,SUB)
        for z,ram in enumerate((r,now)):
            x=400+745*z
            self.text((f"判断入力  F{4*t.index}" if not z else f"映像  F{t.frame}  "+("終了" if t.frame==t.frames else "参考"))+
                      f"    残 {ram[17]}    基準X {ram[26]}    自機 {ram[28]}",x,y+5,17,WHITE if not z else SUB,True)
            bits=BITS[ram[18:24]&63]
            xs=extra(ram,"O4-X")
            if not z and method!="O1":
                data=t.values["x"][-36:].reshape(6,6)
                if method=="O4-B":
                    bits=data
                else:
                    xs=np.rint(data*255).astype(int)
            for i in range(6):
                j=5-i
                yy=y+42+i*18
                self.text(f"{18+j}   {ram[18+j]:02d}",x,yy-7,13,SUB)
                for col,b in enumerate(bits[j]):
                    self.rect(x+78+col*19,yy-5,14,11,MINT if b else GRID,2)
                self.rect(x+217,yy,246,1,GRID)
                for u in xs[j]:
                    if u:
                        self.rect(x+217+int(u)*2-42,yy-4,11,9,BLUE,2)
                self.text("  ".join(str(u) for u in xs[j]),x+480,yy-10,15,BLUE)
            self.rect(x+217+int(ram[28])*2-42,y+139,13,5,GOLD,2)

    def curve(self,t,y):
        self.rect(32,y,1856,self.chart)
        text=self.text
        text(t.name,54,y+14,22,WHITE,True)
        text("学習 seed    "+str(t.training_seed or "―"),54,y+54,17,BLUE)
        text(f"ゲーム seed    {t.seed}",54,y+83,17,SUB)
        if not t.curve:
            text("検証曲線の対応データなし",502,y+40,20,SUB)
            return
        best=max(v for _,v in t.curve)
        text("検証20試合平均",470,y+14,19,SUB)
        text(f"最高   {best:.2f} 点",470,y+51,23,MINT,True)
        floor=y+self.chart-36
        line=pg.draw.line
        for v in (0,.5,1):
            yy=floor-v*(self.chart-62)
            line(self.screen,GRID,(778,yy),(1828,yy))
            text(f"{best*v:.0f}",762,yy-12,15,SUB,False,1)
        xy=lambda s,v:(778+1050*s/5000000,floor-(self.chart-62)*v/max(1,best))
        pts=[xy(s,v) for s,v in t.curve]
        if len(pts)>1:
            pg.draw.aalines(self.screen,MINT,False,pts)
        for i in range(6):
            text(f"{i*100}万",778+210*i,floor+6,15,SUB,False,.5)
        px,py=xy(t.step,dict(t.curve).get(t.step,0))
        line(self.screen,GOLD,(px,y+12),(px,floor),2)
        pg.draw.circle(self.screen,GOLD,(px,py),6)

    def draw(self,t,speed=1,paused=False,loop=False):
        self.screen.fill(BG)
        self.text("SPACE INVADERS",36,19,31,MINT,True)
        self.text("ニューラルネットワーク観戦",385,26,23,WHITE,True)
        if t.penalty_view:
            self.text(t.method,726,13,19,GOLD,True)
            self.text(f"生得点 {t.score}    累積減点 {t.penalty:g}    学習報酬相当 {t.score-t.penalty:g}",726,41,18,MINT,True)
        else:
            self.text(t.method,726,25,21,GOLD,True)
        self.text(("固定モデル   /   最大Qを指示   /   探索なし" if t.net else "学習記録   /   探索判定不明")+
                  f"      {t.index+1:,} / {len(t.actions):,}  判断",1885,26,21,SUB,False,1)
        if self.panel and t.net:
            self.chart=max(self.chart,155)
        h=910-(self.chart+16 if self.graph and not self.only else 0)
        w=int(1840*self.split)
        if not self.only:
            self.game(t,w,h)
            if self.graph:
                (self.formation if self.panel and t.net else self.curve)(t,h+102)
        x=32 if self.only else 48+w
        self.network(t,x,1888-x,h)
        self.rect(34,1013,1852,7,GRID,4)
        u=1852*t.frame/t.frames
        self.rect(34,1013,u,7,MINT,4)
        pg.draw.circle(self.screen,MINT,(34+int(u),1016),8)
        self.text(("一時停止" if paused else "再生中")+f"   {speed:g}×    "+("ループ   " if loop else "")+
                  stamp(t.frame/60)+"  /  "+stamp(t.frames/60),34,1034,18,WHITE,True)
        self.text("SPACE  再生・停止     →  1フレーム     D  1判断     R  記録     M  モデル     H  操作",1884,1034,18,SUB,False,1)
        if self.edge_info:
            side={35:"左端",117:"右端"}.get(t.x,"内側")
            alert=t.out_frames>=60
            status=f"X {t.x:3}   {side}     外向き指示 {t.out_frames/60:.2f} 秒"
            self.text(status+("   継続中" if alert else "")+"    [E]",554,1034,17,GOLD if alert else BLUE,True)
        if self.help:
            self.rect(465,195,990,790,"#162b44")
            self.text("観戦の操作    /    H で閉じる",530,239,30,MINT,True)
            for i,(k,s) in enumerate([
                ("Space   /   ← →   /   D","再生・停止   /   1フレーム   /   次の判断"),
                ("1  2  3  4  5  6","速度  0.1   0.25   0.5   1   2   4 倍"),
                ("L   /   下のバー","ループ切替   /   再生位置を指定"),
                ("R   /   M   /   G","記録選択   /   モデル選択   /   新しいゲームseed"),
                ("A   B   C   /   I","簡易・詳細・全体   /   番号と活性値"),
                ("ホイール   /   ドラッグ","ネットワークの縦倍率   /   上下移動"),
                ("↑ ↓   /   ＋ −","接続本数   /   発光強度"),
                ("N   /   T   /   F","ネット単独   /   曲線   /   全画面"),
                ("Z X   /   J K","ゲーム幅   /   曲線の高さ"),
                ("E   /   Esc","端の情報と注意表示の切替   /   観戦終了")]):
                self.text(k,530,325+i*50,20,BLUE,True)
                self.text(s,887,325+i*50,20)
            self.text("P 配置・曲線    U 追加入力群    , / .  編隊変化の直前・直後",530,287,17,GOLD)
            self.text("ジャンプ    /    グレーは未到達",530,841,18,SUB,True)
            self.text("F11 初回残機減少    [ 最終被弾候補    ] 最終残機減少",869,841,17,BLUE,True)
            for i,(k,name) in enumerate([("6","残6体"),("3","残3体"),("1","残1体"),("hit","初被弾候補"),("stage","第2面"),
                                       ("s2_6","2面 残6"),("s2_3","2面 残3"),("s2_1","2面 残1"),("last","最終撃破"),("over","終了1秒前")]):
                self.text(f"F{i+1}  {name}",510+184*(i%5),884+46*(i//5),18,MINT if k in t.jumps() else "#698098",True)
        return self.screen
