from pathlib import Path

import imageio_ffmpeg

from .episodes import replay


def export(path, output, height=720, seconds=None):
    """Replay at native frame cadence. Preserve the prototype's 640:630 display ratio."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if seconds is not None and seconds <= 0:
        raise ValueError("Duration must be positive")
    width = height * 16 // 9
    game_width = 2 * round(height * 640 / 630 / 2)
    vf = (f"scale={game_width}:{height}:flags=neighbor,"
          f"pad={width}:{height}:(ow-iw)/2:0:black,setsar=1")
    writer = imageio_ffmpeg.write_frames(
        str(output), (160, 210), fps=60, codec="libx264", macro_block_size=1,
        pix_fmt_out="yuv420p", quality=None, output_params=[
            "-vf", vf, "-crf", "16", "-preset", "veryfast", "-threads", "4", "-movflags", "+faststart"])
    frames = 0

    def capture(view):
        nonlocal frames
        if seconds is None or frames < 60*seconds:
            writer.send(view.tobytes())
            frames += 1

    writer.send(None)
    try:
        result = replay(path, capture=capture)
    finally:
        writer.close()
    if not output.exists() or not output.stat().st_size:
        raise RuntimeError("FFmpeg failed to write the recording")
    return dict(result, video_frames=frames, file=str(output))
