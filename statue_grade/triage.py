import json,cv2,numpy as np,collections,sys
W="/tmp/claude-0/s/596377166730/scratchpad/work"; D,FL,OUT=sys.argv[1:4]
F=json.load(open(FL))["flags"]
def touch(f,o):
    if f<0: return False
    m=cv2.imread(f"{D}/{f:05d}.png",0)==o; return m[:4].any() or m[-4:].any() or m[:,:4].any() or m[:,-4:].any()
edge=0; rr=collections.defaultdict(set)
for f,x in F.items():
    f=int(f)
    for o,r in x.items():
        o=int(o)
        if touch(f,o) or touch(f-1,o): edge+=1
        else: rr[f].add(o)
runs=[]
for f in sorted(rr):
    if runs and f-runs[-1][1]<=1: runs[-1][1]=f; runs[-1][2]|=rr[f]
    else: runs.append([f,f,set(rr[f])])
runs=[[a,b,sorted(s)] for a,b,s in runs]
json.dump(dict(edge=edge,runs=runs),open(OUT,"w")); print("edge-explained",edge,"| remaining runs",len(runs),"frames",sum(b-a+1 for a,b,_ in runs),runs)
