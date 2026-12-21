"""Task 5: sensors (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
# ---------- sensors ----------
def skew(img,readout_ms,v=400):
    out=img.copy(); H=img.shape[0]
    for r in range(H):
        s=px(v*readout_ms/1000*r/H); out[r]=np.roll(img[r],s,axis=0)
    return out
line=np.vstack([base[r:r+1] for r in range(base.shape[0])])
nosync=cv2.resize(line,(1600,int(1200/1.1)))
nosync=cv2.copyMakeBorder(nosync,0,1200-nosync.shape[0],0,0,cv2.BORDER_CONSTANT)
save('sensors.png',np.hstack([label(small(i,400),t) for i,t in [(blur(base,1.6),'A: 4 ms blur'),(skew(base,30),'A: rolling skew 30 ms'),(blur(base,0.04),'B: global + 0.1 ms strobe'),(nosync,'C: belt +10%, no sync')]]))
R['blur']={str(e):[400*e/1000,pinimg(e)] for e in (0.1,1,4)}
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
