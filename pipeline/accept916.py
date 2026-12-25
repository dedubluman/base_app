"""Acceptance of the delivered mp4: container facts, A / B / C measured against the photos, no repeated frames.   python -m pipeline.accept916"""
import json, subprocess
import numpy as np, cv2
from .common import *
from .check916 import anchor
MP4 = REPO / "output" / "GX012676_graded_9x16.mp4"; T = json.loads((WORK / "timemap.json").read_text())["out"]


def grab(j): b = subprocess.run(["ffmpeg", "-v", "error", "-i", str(MP4), "-vf", f"select=eq(n\\,{j}),scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout; return np.frombuffer(b, np.uint8).reshape(1920, 1080, 3).astype(np.float32) / 255


if __name__ == "__main__":
    print(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_frames,duration,color_range,color_space,color_transfer,color_primaries,bit_rate", "-of", "default=nw=1", str(MP4)], capture_output=True, text=True).stdout.replace("\n", " "))
    for k in (1, 2, 3): j = next(j for j, o in enumerate(T) if len(o["s"]) == 1 and o["s"][0][0] == ANCHORS[k] and o["s"][0][2] == 0); print("output frame", j, f"= {j / 30:.2f} s"); anchor(grab(j), k)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(MP4), "-vf", "scale=270:480:flags=area,format=gray", "-f", "rawvideo", "-"], stdout=subprocess.PIPE); A = np.frombuffer(p.stdout.read(), np.uint8).reshape(-1, 480, 270).astype(np.float32); d = np.abs(np.diff(A, axis=0)).mean((1, 2)); print("frames", len(A), "| difference between neighbours: min %.3f at %d, median %.3f, max %.3f at %d" % (d.min(), d.argmin(), np.median(d), d.max(), d.argmax()))
