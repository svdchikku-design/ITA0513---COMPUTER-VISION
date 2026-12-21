"""Task 8: illumination (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
# ---------- illumination ----------
yy,xx=np.mgrid[0:1200,0:1600]
ill={'A ambient':0.65+0.5*xx/1600,'B dome':1-0.08*(((xx-800)/800)**2+((yy-600)/600)**2)/2}
R['illum']={k:float((v.max()-v.min())/(v.max()+v.min())*100) for k,v in ill.items()}
shaded=np.clip(base*ill['A ambient'][...,None],0,255).astype(np.uint8)
flat=cv2.cvtColor(shaded,cv2.COLOR_BGR2GRAY).astype(np.float32)/ill['A ambient']
flat=np.clip(flat,0,255).astype(np.uint8)
gs=cv2.cvtColor(shaded,cv2.COLOR_BGR2GRAY); g0=cv2.cvtColor(base,cv2.COLOR_BGR2GRAY)
R['ff']=[float(np.abs(gs.astype(float)-g0).mean()),float(np.abs(flat.astype(float)-g0).mean())]
save('illum.png',np.hstack([label(cv2.cvtColor(small(i,480),cv2.COLOR_GRAY2BGR),t) for i,t in [(gs,'uneven hall light'),(flat,'after flat-field')]]))
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
