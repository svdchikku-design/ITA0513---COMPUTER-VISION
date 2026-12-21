"""Task 10: adaptation (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
# ---------- task 10 ----------
R['t10']={}
for k,(mmpp,exp) in {'A retain':(0.075,0.1),'B modify':(120/4096,0.05),'C redesign':(120/4096,0.04)}.items():
    R['t10'][k]=dict(mmpp=mmpp,px=0.1/mmpp,blur=800*exp/1000,contrast=pinimg(exp,mmpp,0.1,800))
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
