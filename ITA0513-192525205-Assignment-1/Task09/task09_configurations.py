"""Task 9: configurations (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
# ---------- complete configurations ----------
def cfg(img,kind,seed):
    r=np.random.default_rng(seed)
    if kind=='A':
        img=np.clip(img*r.uniform(0.75,1.15),0,255).astype(np.uint8); img=blur(img,1.6)
        img=cv2.resize(cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA),(1600,1200))
        img=cv2.imdecode(cv2.imencode('.jpg',img,[1,75])[1],1)
    else: img=blur(img,0.04)
    return img
R['cfg']={}
for k in 'ABC':
    data=[(cfg(x[0],'A' if k=='A' else 'B',i),)+x[1:] for i,x in enumerate(test)]
    R['cfg'][k]=evaluate(data,'B' if k=='A' else 'C')[0]
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
