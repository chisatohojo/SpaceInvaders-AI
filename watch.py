"""Live three-wave challenge. Scored controls are recomputed for every decision."""
import argparse
import json
import secrets
from pathlib import Path
import numpy as np
from benchmark import MODEL, LIMIT
from agent import game
from pilot import Pilot
from legacy_watch import Dashboard, pg, SIZE

BG = '#090f1c'
PLATE = '#192439'
LINE = '#2a3b55'
WHITE = '#f2f6fa'
GRAY = '#9db1c9'
TEAL = '#4be6bc'
GOLD = '#ffce70'
LILAC = '#b4a0ff'


class Monitor(Dashboard):
    def draw(self, screen, remaining, score, lives, frames, move, net, completed, goal, seed):
        canvas = self.canvas
        canvas.fill(BG)
        def box(color,x,y,w,h,r=0):
            pg.draw.rect(canvas,color,(x,y,w,h),border_radius=r)
        txt = self.text
        box(LINE,31,44,642,632)
        rgb = pg.image.frombuffer(screen.tobytes(),(160,210),'RGB')
        canvas.blit(pg.transform.scale(rgb,(640,630)),(32,45))
        box(TEAL,716,45,9,16,2)
        txt('ATARI 2600     /     NEURAL PILOT',738,54,23,TEAL)
        txt('SPACE INVADERS',714,105,54,WHITE)
        box(LINE,716,147,521,2)
        for x, label, value, color in [(716,'SCORE',f'{score:05d}',WHITE),
                                       (933,'LIVES',str(lives),GOLD),
                                       (1092,'TIME',f'{frames//3600:02}:{frames//60%60:02}',WHITE)]:
            txt(label,x,181,23,GRAY)
            txt(value,x-1,222,56,color)
        wave = completed + int(remaining > 0)
        txt(f'WAVE  {wave:02d} / {goal:02d}' if goal else f'WAVE  {wave:02d}',716,290,29,WHITE)
        status = f'{36-remaining:02d} / 36' if remaining else 'WAVE CLEAR'
        txt(status,1237,290,28,TEAL,'right')
        for i in range(36):
            box(TEAL if i<36-remaining else PLATE,716+int(i*14.5),315,12,21,2)
        txt('TOTAL KILLS',716,362,22,GRAY)
        kills = completed*36+(36-remaining if remaining else 0)
        txt(f'{kills:03d}',1237,362,26,WHITE,'right')
        box(LINE,716,392,521,1)
        txt('NEURAL ACTIVITY',716,425,23,GRAY)
        txt('4  /  16  /  3',1237,425,23,GRAY,'right')
        for i,v in enumerate(net.h):
            x = 716+i*33
            box(PLATE,x,449,26,65,4)
            h = round(30*abs(v))
            box(TEAL if v>0 else LILAC,x+1,481-h if v>0 else 481,24,h,2)
            box('#53657d',x,480,26,2)
        txt('MOVEMENT',716,558,23,GRAY)
        txt('AUTO FIRE',1237,558,23,GOLD,'right')
        for i,(key,name) in enumerate([(12,'LEFT'),(1,'HOLD'),(11,'RIGHT')]):
            x = 716+i*177
            box(TEAL if move==key else PLATE,x,578,167,49,6)
            txt(name,x+83,603,27,BG if move==key else GRAY,'centerx')
        txt(f'SEED  {seed}',716,669,21,GRAY)
        txt('15 DECISIONS / SEC',1237,669,21,GRAY,'right')
        return canvas


def run(args):
    demo = None
    if not args.random and args.seed is None:
        demo = json.loads(Path(args.demo).read_text())
    seed = demo['seed'] if demo else (secrets.randbelow(1000000)+6000000 if args.random else args.seed)
    print('Seed',seed,flush=True)
    net = Pilot(args.model)
    env = game(seed,skip=1)
    dash = Monitor()
    writer = window = None
    if args.record:
        import imageio_ffmpeg
        writer = imageio_ffmpeg.write_frames(args.record,SIZE,fps=60,codec='libx264',
            pix_fmt_out='yuv420p',quality=None,output_params=['-crf','16','-preset','veryfast',
            '-threads','4','-movflags','+faststart'])
        writer.send(None)
    elif not args.headless:
        pg.display.init()
        window = pg.display.set_mode(SIZE,pg.RESIZABLE)
        pg.display.set_caption('Space Invaders AI   |   Space: pause    Esc: exit')
        clock = pg.time.Clock()
    score = frames = clears = last_clear = 0
    previous = 36
    paused = False
    actions = []
    prev = env.getScreenRGB().copy()
    try:
        while True:
            move = net.act(env.getRAM().tolist())
            actions.append(move)
            for _ in range(4):
                if window:
                    while True:
                        for e in pg.event.get():
                            if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                                return
                            if e.type==pg.KEYDOWN and e.key==pg.K_SPACE:
                                paused = not paused
                        if not paused:
                            break
                        clock.tick(30)
                score += int(env.act(move))
                frames += 1
                remain = int(env.getRAM()[17])
                if previous and remain == 0:
                    clears += 1
                    last_clear = len(actions)
                    print('Wave',clears,'clear',score,'points, lives',env.lives(),flush=True)
                previous = remain
                if writer or window:
                    raw = env.getScreenRGB()
                    view = dash.draw(np.maximum(prev,raw),remain,score,env.lives(),frames,
                                     move,net,clears,args.waves,seed)
                    prev = raw.copy()
                    if writer:
                        writer.send(pg.image.tobytes(view,'RGB'))
                    else:
                        target = view.get_rect().fit(window.get_rect())
                        window.fill(BG)
                        window.blit(pg.transform.scale(view,target.size),target)
                        pg.display.flip()
                        clock.tick(60)
                if env.game_over():
                    break
            if env.game_over() or (args.waves and (clears>=args.waves or len(actions)-last_clear>=LIMIT)):
                break
        print(dict(clears=clears,score=score,lives=env.lives(),frames=frames,steps=len(actions)))
        if demo is not None and args.waves==3:
            if (actions,score,env.lives(),clears)!=(demo['actions'],demo['score'],demo['lives'],demo['clears']):
                raise RuntimeError('Decisions differ from the saved reference')
            print('All NN actions match.')
        if writer:
            last = pg.image.tobytes(view,'RGB')
            for _ in range(120):
                writer.send(last)
        if window:
            while True:
                if any(e.type in (pg.QUIT,pg.KEYDOWN) for e in pg.event.get()):
                    break
                clock.tick(30)
    finally:
        if writer:
            writer.close()
        pg.quit()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',default=MODEL)
    parser.add_argument('--demo',default='trial/showcase.json')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--random',action='store_true')
    which.add_argument('--seed',type=int)
    parser.add_argument('--record')
    parser.add_argument('--waves',type=int,default=3,help='0 for endurance')
    parser.add_argument('--headless',action='store_true')
    run(parser.parse_args())
