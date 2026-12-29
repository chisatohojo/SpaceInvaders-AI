"""Native frame-by-frame export. No audio, capture device or live window required."""
from pathlib import Path
import time
import imageio_ffmpeg as ff
from phase20.common import save
from . import WORK,RESULT
from .playback import Playback
from .render import Canvas,pg,SIZE

DEST=WORK/"network_preview"


def export(progress=None,latest=False):
    DEST.mkdir(exist_ok=True,parents=True)
    RESULT.mkdir(exist_ok=True,parents=True)
    examples=[(27,"formal_perfect"),(28,"formal_perfect"),(28,"formal_highest"),(28,"train_highest")]
    if latest:
        examples.extend([(29,"formal_highest"),(29,"train_highest")])
    results=[]
    for i,(phase,tag) in enumerate(examples):
        movie=tag=="formal_perfect"
        n=900 if movie else 1
        if progress:
            progress.stage(i,len(examples),"観戦","動画生成・観戦リプレイ検証 "+str(phase)+" "+tag,n)
        t=Playback(Path(f"research/phase{phase}/replays/{tag}.json"))
        t.seek(t.frames)
        row=dict(phase=phase,replay=tag,score=t.score,frames=t.frames,actions=len(t.actions),
                 checked=len(t.layers),seed=t.seed,model=t.name,step=t.step)
        c=Canvas()
        prefix=f"watch{phase}_{tag}"
        start=min(600,t.frames-n)
        t.seek(start)
        if movie:
            path=DEST/(prefix+".mp4")
            writer=ff.write_frames(str(path),SIZE,fps=60,quality=8,codec="libx264",macro_block_size=1,
                                   output_params=["-preset","veryfast","-threads","3","-movflags","+faststart"])
            writer.send(None)
            before=time.perf_counter()
            try:
                for j in range(n):
                    t.seek(start+j)
                    frame=c.draw(t)
                    if j==180:
                        pg.image.save(frame,str(RESULT/(prefix+".png")))
                    writer.send(pg.image.tobytes(frame,"RGB"))
                    if progress:
                        progress.tick(j+1)
            finally:
                writer.close()
            count,seconds=ff.count_frames_and_secs(str(path))
            reader=ff.read_frames(str(path))
            meta=next(reader)
            reader.close()
            assert count==n and seconds==15 and meta["fps"]==60 and meta["size"]==SIZE
            row.update(movie=str(path),count=count,duration=seconds,fps=60,size=list(SIZE),render_s=time.perf_counter()-before)
        else:
            pg.image.save(c.draw(t),str(RESULT/(prefix+".png")))
            if progress:
                progress.tick(1)
        print(row,flush=True)
        results.append(row)
    save(RESULT/"preview.json",results)


if __name__=="__main__":
    export(latest=(RESULT/"replays/formal_highest.json").exists())
