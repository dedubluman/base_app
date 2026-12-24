"""Acceptance of the delivered mp4: decode the two anchor frames and measure them against the reference photos.   python -m pipeline.accept916"""
import json, subprocess
import numpy as np, cv2
from .common import *
from .check916 import anchor
MP4 = REPO / "output" / "GX012724_graded_9x16.mp4"; T = json.loads((WORK / "timemap.json").read_text())["out"]
for rk in (2, 1):
    j = next(j for j, o in enumerate(T) if len(o["s"]) == 1 and o["s"][0][0] == ANCHORS[rk] and o["s"][0][2] == 0)
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", str(MP4), "-vf", f"select=eq(n\\,{j}),scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    print("output frame", j, f"= {j / 30:.2f} s"); anchor(np.frombuffer(b, np.uint8).reshape(1920, 1080, 3).astype(np.float32) / 255, rk)
