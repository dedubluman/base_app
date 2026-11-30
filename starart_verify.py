#!/usr/bin/env python3
"""Step 5: verify the deliverable (container/codec specs, frame count, audio, colour tags, mask stability)."""
import argparse, json, subprocess, sys
from pathlib import Path


def probe(p):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--layout", default="pillarbox"); ap.add_argument("--report", type=Path, default=Path("out/diag/report.json"))
    a = ap.parse_args()
    src, out = probe(a.input), probe(a.output)
    sv = next(s for s in src["streams"] if s["codec_type"] == "video"); ov = next(s for s in out["streams"] if s["codec_type"] == "video")
    sa = [s for s in src["streams"] if s["codec_type"] == "audio"]; oa = [s for s in out["streams"] if s["codec_type"] == "audio"]
    want = (1080, 1920) if a.layout == "portrait" else (1920, 1080)
    checks = {
        "container is mp4": a.output.suffix == ".mp4" and "mp4" in out["format"]["format_name"],
        "codec h264": ov["codec_name"] == "h264",
        f"resolution {want[0]}x{want[1]}": (ov["width"], ov["height"]) == want,
        "pix_fmt yuv420p": ov["pix_fmt"] == "yuv420p",
        "frame rate preserved": ov["r_frame_rate"] == sv["r_frame_rate"],
        "frame count preserved": ov.get("nb_frames") == sv.get("nb_frames"),
        "audio preserved": (len(sa) == len(oa)) and (not oa or abs(float(oa[0]["duration"]) - float(sa[0]["duration"])) < 0.1),
        "colour tags bt709/tv": (ov.get("color_space"), ov.get("color_primaries"), ov.get("color_transfer"), ov.get("color_range")) == ("bt709", "bt709", "bt709", "tv"),
        "duration matches": abs(float(out["format"]["duration"]) - float(src["format"]["duration"])) < 0.1,
    }
    if a.report.exists():
        r = json.loads(a.report.read_text())
        for nm, o in r["objects"].items():
            checks[f"{nm}: no empty mattes"] = not o["empty_frames"]
            checks[f"{nm}: final min flow-IoU >= 0.8"] = o["final_min_neighbour_iou"] >= 0.8
            checks[f"{nm}: final area jump <= 18%"] = o["final_max_area_dev"] <= 0.18
    bad = 0
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k); bad += (not v)
    print(json.dumps({k: ov.get(k) for k in ("codec_name", "profile", "width", "height", "pix_fmt", "r_frame_rate", "nb_frames", "bit_rate", "color_space", "color_range")}))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
