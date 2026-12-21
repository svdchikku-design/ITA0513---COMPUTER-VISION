"""Task 3: colour spaces (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
# ---------- colour spaces ----------
def patch(col,gain,seed):
    img,c,_=strip('ok',col,seed,gain=gain); return [img[y-35:y+35,x-35:x+35] for x,y in c]
def conv(p,s):
    if s=='RGB': return np.median(p.reshape(-1,3),0)
    q=cv2.cvtColor(p,cv2.COLOR_BGR2HSV if s=='HSV' else cv2.COLOR_BGR2LAB).reshape(-1,3).astype(float)
    m=np.median(q,0)
    if s=='HSV':
        a=m[0]*np.pi/90; return np.array([np.cos(a)*m[1],np.sin(a)*m[1]])   # circular hue
    return m[1:]
R['colour']={}
fig,ax=plt.subplots(1,3,figsize=(10,3.2))
for a,s in zip(ax,['RGB','HSV','LAB']):
    ref={c:np.mean([conv(p,s) for p in patch(c,1.0,11)],0) for c in COL}
    res={}
    for gain in (1.0,0.6,0.5):
        ok=tot=0
        for col in COL:
            for p in patch(col,gain,21):
                f=conv(p,s); pr=min(ref,key=lambda k:np.linalg.norm(ref[k]-f)); ok+=pr==col; tot+=1
                if gain in(1.0,0.6):
                    xy=(f[2],f[1]) if s=='RGB' else (f[0],f[1])
                    a.scatter(*xy,c={'white':'gray','yellow':'gold','pink':'deeppink'}[col],marker='o' if gain==1 else 'x')
        res[str(gain)]=ok/tot
    t=time.perf_counter()
    for _ in range(300): conv(p,s)
    res['ms']=(time.perf_counter()-t)/300*1000
    R['colour'][s]=res; a.set_title({'RGB':'R vs G','HSV':'HSV (S·cos H, S·sin H)','LAB':'a* vs b*'}[s])
plt.tight_layout(); plt.savefig('outputs/colour.png',dpi=150); plt.close()
a=np.uint8([[250]]); b=np.uint8([[10]]); R['overflow']=[int(cv2.add(a,b)[0,0]),int((a+b)[0,0])]
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
