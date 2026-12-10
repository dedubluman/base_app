import sys
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
pred=build_predictor()
m=pred.model
for nm,o in (("model",m),("detector",getattr(m,"detector",None)),("tracker",getattr(m,"tracker",None))):
    if o is None: continue
    for k,v in sorted(vars(o).items()):
        if any(s in k.lower() for s in ("thresh","score","hotstart","confirm","nms","min_","keep","presence")) and isinstance(v,(int,float,bool,str)):
            print(nm,k,v)
