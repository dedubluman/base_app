"""Downloads the original video of a shared iCloud Photos album, the way its public web page does it:
    python freedive25/fetch.py https://photos.icloud.com/shared/album/TOKEN work/original.mov
It takes the largest original in the album, never one of the smaller copies iCloud also keeps, and checks the size of what arrived."""
import base64, json, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path
CLOUD = "/database/1/com.apple.photos.cloud/production/"

def post(url, body, **query):
    q = urllib.request.Request(url+"?"+urllib.parse.urlencode(dict(query, remapEnums="true", getCurrentSyncToken="true")), json.dumps(body).encode(),
                               {"Content-Type": "text/plain", "Origin": "https://photos.icloud.com", "Referer": "https://photos.icloud.com/", "User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(q, timeout=60))

def videos(link):
    """all videos of the album: (pixels, bytes, name, width, height, download address)"""
    r = post("https://ckdatabasews.icloud.com"+CLOUD+"public/records/resolve", {"shortGUIDs": [{"value": urllib.parse.urlparse(link).path.rstrip("/").split("/")[-1]}]})["results"][0]; a = r.get("anonymousPublicAccess")
    if not a: sys.exit("iCloud does not open this album to everyone with the link (wrong, expired or restricted): "+str(r.get("reason") or r.get("serverErrorCode") or "no reason given"))
    V, sync = [], None
    while True:
        z = post(a["databasePartition"].rstrip("/")+CLOUD+"shared/changes/zone", {"zones": [dict({"zoneID": r["zoneID"], "resultsLimit": 200}, **({"syncToken": sync} if sync else {}))]}, publicAccessAuthToken=a["token"])["zones"][0]; sync = z.get("syncToken")
        for x in z.get("records", []):
            f = {k: v.get("value") for k, v in x.get("fields", {}).items() if isinstance(v, dict)}; o = f.get("resOriginalRes") or {}
            if x.get("recordType") == "CPLMaster" and o.get("downloadURL") and any(w in str(f.get("itemType"))+str(f.get("resOriginalFileType")) for w in ("movie", "mpeg", "video", "quicktime")):
                V.append((int(f["resOriginalWidth"])*int(f["resOriginalHeight"]), int(o.get("size") or f.get("resOriginalFileSize") or 0), base64.b64decode(f.get("filenameEnc") or "").decode(errors="replace"), f["resOriginalWidth"], f["resOriginalHeight"], o["downloadURL"]))
        if not z.get("moreComing"): return sorted(V, reverse=True)

def main(link, out):
    V = videos(link)
    if not V: sys.exit("no video in this album")
    for _, n, name, w, h, _ in V: print(f"{name}: {w}x{h}, {n/1e6:.0f} MB")
    _, size, name, _, _, url = V[0]; out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sS", "-f", "--retry", "5", "-C", "-", "-o", str(out), "-K", "-"], input=f'url = "{url.replace("${f}", "original.mov")}"\n', text=True, check=not (out.exists() and out.stat().st_size == size)); got = out.stat().st_size
    if size and got != size: sys.exit(f"{out} has {got} bytes instead of {size}: run it again, it goes on where it stopped")
    print("saved", name, "as", out, f"({got} bytes)")

if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(*sys.argv[1:])
