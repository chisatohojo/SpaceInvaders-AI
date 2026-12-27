"""Run the trained controller in ALE. Display or record the live session."""
import argparse
import json
import os
from pathlib import Path
import secrets
import numpy as np
os.environ['PYGAME_HIDE_SUPPORT_PROMPT']='1'
import pygame as pg
from agent import game, Policy

SIZE=(1280,720)
INK='#f1f5ff'
SUB='#a1aec7'
MINT='#64f1bc'
VIOLET='#b098ff'
DARK='#0c1020'
PANEL='#1b2339'
LABEL={1:'HOLD',12:'LEFT',11:'RIGHT'}

class Dashboard:
    def __init__(self):
        pg.font.init()
        self.canvas=pg.Surface(SIZE)
        self.fonts={}
    def text(self,s,x,y,size,color=INK,align='left'):
        if size not in self.fonts:
            self.fonts[size]=pg.font.Font(None,size)
        label=self.fonts[size].render(str(s),True,color)
        rect=label.get_rect()
        setattr(rect,align,x)
        rect.centery=y
        self.canvas.blit(label,rect)

    def draw(self,screen,r,seed,score,lives,frames,action,hidden,clear):
        surface=self.canvas
        surface.fill(DARK)
        rect=lambda color,x,y,w,h,rad=0:pg.draw.rect(surface,color,(x,y,w,h),border_radius=rad)
        rect(PANEL,31,44,642,632)
        rgb=pg.image.frombuffer(screen.tobytes(),(160,210),'RGB')
        surface.blit(pg.transform.scale(rgb,(640,630)),(32,45))
        tx=self.text
        tx('SPACE INVADERS',720,70,53)
        tx('ATARI 2600    /    NEURAL CONTROLLER',722,112,24,MINT)
        rect(PANEL,720,145,518,2)
        tx('SCORE',721,183,24,SUB)
        tx('LIVES',942,183,24,SUB)
        tx('TIME',1104,183,24,SUB)
        tx(f'{score:04}',719,230,62)
        tx(lives,942,230,62)
        tx(f'{frames//3600:02}:{frames//60%60:02}',1103,230,54)
        kills=36 if clear else max(0,36-r[17])
        tx('WAVE 01  >  02' if clear and r[25]==1 else 'WAVE 01',721,299,25,SUB)
        tx('CLEARED' if clear else f'{kills:02} / 36',1238,299,31,MINT,'right')
        for i in range(36):
            rect(MINT if i<kills else PANEL,721+14*i,324,11,22,2)
        tx('HIDDEN LAYER',721,405,24,SUB)
        tx('8 NEURONS',1238,405,23,SUB,'right')
        for i,v in enumerate(hidden):
            x=721+65*i
            rect(PANEL,x,433,56,75,5)
            h=round(35*abs(v))
            rect(MINT if v>0 else VIOLET,x+2,470-h if v>0 else 470,52,h,3)
            rect('#65718c',x,469,56,2)
        tx('MOVEMENT',721,561,24,SUB)
        tx('AUTO FIRE',1238,561,23,VIOLET,'right')
        for i,k in enumerate((12,1,11)):
            x=721+i*174
            rect(MINT if action==k else PANEL,x,584,158,50,7)
            tx(LABEL[k],x+79,610,28,DARK if action==k else SUB,'centerx')
        tx(f'SEED  {seed}',721,668,21,SUB)
        tx('60 FPS    /    15 DECISIONS PER SEC',1238,668,21,SUB,'right')
        return surface

def run(args):
    demo=json.loads(Path(args.demo).read_text()) if args.seed is None and not args.random else None
    seed=demo['seed'] if demo else (secrets.randbelow(1000000)+3000000 if args.random else args.seed)
    print('Seed',seed,flush=True)
    weights=np.load(args.model,allow_pickle=False)
    learner=Policy(weights)
    a=game(seed,skip=1)
    dash=Dashboard()
    writer=window=None
    if args.record:
        import imageio_ffmpeg
        writer=imageio_ffmpeg.write_frames(args.record,SIZE,fps=60,codec='libx264',
            pix_fmt_out='yuv420p',quality=None,output_params=['-crf','17','-preset','veryfast',
            '-threads','4','-movflags','+faststart'])
        writer.send(None)
    elif not args.headless:
        pg.display.init()
        window=pg.display.set_mode(SIZE,pg.RESIZABLE)
        pg.display.set_caption('Space Invaders NN    |    Space: pause    Esc: exit')
        clock=pg.time.Clock()
    score=frames=0
    paused=clear=False
    moves=[]
    prev=a.getScreenRGB().copy()
    try:
        for t in range(args.limit):
            move=learner.act(a.getRAM().tolist())
            moves.append(move)
            for k in range(4):
                if window:
                    while True:
                        for e in pg.event.get():
                            if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                                return
                            if e.type==pg.KEYDOWN and e.key==pg.K_SPACE:
                                paused=not paused
                        if not paused:
                            break
                        clock.tick(30)
                score+=int(a.act(move))
                frames+=1
                r=a.getRAM()
                clear=clear or int(r[17])==0
                if window or writer:
                    raw=a.getScreenRGB()
                    # Two-frame max pooling makes the Atari multiplexed bullets visible.
                    view=dash.draw(np.maximum(prev,raw),r,seed,score,a.lives(),frames,move,learner.h,clear)
                    prev=raw.copy()
                    if writer:
                        writer.send(pg.image.tobytes(view,'RGB'))
                    else:
                        target=view.get_rect().fit(window.get_rect())
                        window.fill(DARK)
                        window.blit(pg.transform.scale(view,target.size),target)
                        pg.display.flip()
                        clock.tick(60)
                if a.game_over():
                    break
            if clear or a.game_over():
                break
        print(dict(clear=clear,score=score,lives=a.lives(),frames=frames,steps=len(moves)))
        if demo is not None:
            if (moves,score,a.lives(),clear)!=(demo['actions'],demo['score'],demo['lives'],demo['clear']):
                raise RuntimeError('Run differs from reference. Check Python and ALE versions.')
            print('All NN decisions match the reference run.')
        # Let the last explosion and the arrival of wave 2 play out.
        # The post-clear frames are outside the scored interval.
        if clear and (window or writer):
            for j in range(120):
                if j%4==0:
                    move=learner.act(a.getRAM().tolist())
                a.act(move)
                raw=a.getScreenRGB()
                view=dash.draw(np.maximum(prev,raw),a.getRAM(),seed,score,a.lives(),frames,move,learner.h,True)
                prev=raw.copy()
                if writer:
                    writer.send(pg.image.tobytes(view,'RGB'))
                if window:
                    if any(e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE) for e in pg.event.get()):
                        return
                    target=view.get_rect().fit(window.get_rect())
                    window.fill(DARK)
                    window.blit(pg.transform.scale(view,target.size),target)
                    pg.display.flip()
                    clock.tick(60)
        if writer:
            for _ in range(60):
                writer.send(pg.image.tobytes(view,'RGB'))
        if window:
            end=pg.time.get_ticks()+2500
            while pg.time.get_ticks()<end:
                if any(e.type in (pg.QUIT,pg.KEYDOWN) for e in pg.event.get()):
                    break
                clock.tick(30)
    finally:
        if writer:
            writer.close()
        pg.quit()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='results/policy.npy')
    p.add_argument('--demo',default='results/demo.json')
    p.add_argument('--random',action='store_true')
    p.add_argument('--seed',type=int)
    p.add_argument('--record',help='Write a silent 720p60 MP4, without opening a window')
    p.add_argument('--limit',type=int,default=1700)
    p.add_argument('--headless',action='store_true')
    run(p.parse_args())
