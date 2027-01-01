"""contact shadow from the measured ring: where the 0-2 px outside the outline are brighter than both sides (outline as it is or 1 px off; limit of the brief: 1 L), the stone right there gets darker by what is missing. Reads work/precheck.json (or the decoded video: accept2), adds to work/ring_cal.json. python -m shell.ringcal [target] [accept2 json]"""
import sys, json
from shell.base import *
from shell.timemap import build as tm
if __name__ == "__main__":
    T = float(sys.argv[1]) if len(sys.argv) > 1 else .4; cf = WORK / "ring_cal.json"; cal = {int(k): v for k, v in json.loads(cf.read_text()).items()} if cf.exists() else {}; U = [int(i) for i in used()]; new = {}
    if len(sys.argv) > 2:
        u = tm()[0]
        for r in json.loads((WORK / sys.argv[2]).read_text()):
            v = max(q for q in (r["ring"][0], r["ring"][2], r["ring"][3]) if q is not None and np.isfinite(q)) - T
            for i in {int(np.floor(u[r["j"]])), int(np.ceil(u[r["j"]]))}: new[i] = max(new.get(i, -9), v)
    else: new = {r["i"]: max(q for q in (r["ring"][0], r["ring"][2], r["ring"][3]) if np.isfinite(q)) - T for r in json.loads((WORK / "precheck.json").read_text())}
    n = 0
    for i, v in new.items():
        c = cal.get(i, 0.); d = float(np.clip(c + v / .55, 0, 4.)) if v > 0 or c > 0 and len(sys.argv) <= 2 else c
        if abs(d - c) > .05: cal[i] = round(d, 2); n += 1
    cf.write_text(json.dumps({k: cal[k] for k in sorted(cal) if cal[k] > 0})); print("changed", n, "| frames with a contact shadow:", {k: cal[k] for k in sorted(cal) if cal[k] > 0})
