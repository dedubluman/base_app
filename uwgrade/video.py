"""Probe / decode / encode. Decoding reuses ``shades.io`` (10-bit safe float
RGB through an ffmpeg pipe); the encoder is local because this pipeline lets
the caller choose the output canvas."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from shades.io import VideoInfo, iter_frames, probe  # noqa: F401  (re-exported)

from .config import Encode


def parse_size(spec: str | None, info: VideoInfo) -> tuple[int, int]:
    if not spec:
        return info.width, info.height
    w, h = (int(v) for v in spec.lower().split("x"))
    return w - w % 2, h - h % 2


class Encoder:
    """Float RGB frames -> H.264 High / yuv420p / BT.709 .mp4 (source audio is
    stream-copied). Frames cross the pipe as 16-bit RGB; the only 8-bit step is
    the final, dithered yuv420p conversion."""

    def __init__(self, src: Path, dst: Path, info: VideoInfo, enc: Encode):
        self.info, self.enc = info, enc
        self.rng = np.random.default_rng(1234)
        ow, oh = parse_size(enc.size, info)
        self.out_size = (ow, oh)
        vf = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int"
        if (ow, oh) != (info.width, info.height):
            if enc.fit == "cover":
                fit = (f"scale={ow}:{oh}:force_original_aspect_ratio=increase:flags=lanczos,"
                       f"crop={ow}:{oh}")
            else:
                fit = (f"scale={ow}:{oh}:force_original_aspect_ratio=decrease:flags=lanczos,"
                       f"pad={ow}:{oh}:(ow-iw)/2:(oh-ih)/2:color=black")
            vf = fit + "," + vf
        vf += ",format=yuv420p"
        cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb48le",
               "-s", f"{info.width}x{info.height}", "-r", str(info.fps), "-i", "-",
               "-i", str(src), "-map", "0:v:0"]
        if info.has_audio:
            cmd += ["-map", "1:a:0", "-c:a", "copy"]
        cmd += ["-vf", vf, "-c:v", "libx264", "-profile:v", enc.profile,
                "-preset", enc.preset, "-crf", str(enc.crf),
                "-color_primaries", "bt709", "-color_trc", "bt709",
                "-colorspace", "bt709", "-color_range", "tv",
                "-movflags", "+faststart", str(dst)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, rgb: np.ndarray) -> None:
        x = rgb
        if self.enc.dither:
            # +-1 LSB (8 bit) triangular dither breaks up banding in smooth
            # water gradients when the encoder quantises to 8 bit.
            n = (self.rng.random(x.shape[:2] + (1,), np.float32)
                 - self.rng.random(x.shape[:2] + (1,), np.float32)) / 255.0
            x = x + n
        u16 = (np.clip(x, 0, 1) * 65535.0 + 0.5).astype(np.uint16)
        self.proc.stdin.write(u16.tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg encode failed")


def ffprobe_summary(path: Path) -> dict:
    """What a player will see: container, codec, size, fps, pixel format."""
    import json

    d = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=format_name,duration,size,bit_rate:"
         "stream=codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,"
         "nb_frames,color_space,color_range,sample_rate",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout)
    return d
