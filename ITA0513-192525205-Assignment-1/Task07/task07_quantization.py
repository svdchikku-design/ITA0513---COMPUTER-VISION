"""Task 7: quantization (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
rng=np.random.default_rng(1)
# ---------- quantization ----------
R['quant']={}; tiles=[]
for bits in (8,6,5,4):
    step=2**(8-bits); hit=fp=0; con=[]; sz=[]
    for t in range(200):
        delta=rng.uniform(8,12); off=rng.uniform(-6,6)
        h=np.full((60,60),200+off,np.float32); c=h.copy(); c[:,26:34]-=delta
        out=[]
        for im in (h,c):
            u=np.clip(im+rng.normal(0,2,im.shape),0,255).astype(np.uint8); q=(u//step*step+step//2).astype(float)
            prof=q.mean(0); out.append(np.median(prof)-prof[26:34].mean())
        con.append(out[1]); hit+=out[1]>5; fp+=out[0]>5
    g=cv2.cvtColor(base,cv2.COLOR_BGR2GRAY); q=g//step*step
    size=len(cv2.imencode('.png',q)[1])/1024
    R['quant'][str(bits)]=dict(contrast=float(np.mean(con)),sd=float(np.std(con)),det=hit/2,fp=fp/2,png_kb=size)
    ramp=np.tile(np.linspace(170,230,360).astype(np.uint8),(200,1)); ramp[:,170:190]-=10
    tiles.append(label(cv2.cvtColor(ramp//step*step,cv2.COLOR_GRAY2BGR),f'{bits}-bit'))
save('quant.png',np.hstack(tiles))
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
