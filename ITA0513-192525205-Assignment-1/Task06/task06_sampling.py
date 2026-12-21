"""Task 6: sampling (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
# ---------- sampling ----------
R['samp']={}; tiles=[]
rng=np.random.default_rng(1)
for name,(w,h) in {'0.3 MP':(640,480),'2 MP':(1600,1200),'6 MP':(3000,2000)}.items():
    s=120/w; det={}; err=[]; T=[]
    for d in (0.4,0.1):
        hit=0
        for t in range(100):
            fine=np.full((600,600),150,np.float32)      # 0.01 mm/px, 6 mm patch
            cx,cy=rng.integers(250,350,2); cv2.circle(fine,(int(cx),int(cy)),int(d*50),90,-1)
            n=int(round(6/s)); q=cv2.resize(fine,(n,n),interpolation=cv2.INTER_AREA)+rng.normal(0,4,(n,n))
            m=(q<150-25).astype(np.uint8)
            hit+=m.sum()>=2
            if d==0.4 and m.sum(): err.append(abs(2*np.sqrt(m.sum()*s*s/np.pi)-0.4))
        det[str(d)]=hit
    full=cv2.resize(base,(w,h),interpolation=cv2.INTER_AREA)
    for _ in range(20):
        t=time.perf_counter(); g=cv2.cvtColor(full,cv2.COLOR_BGR2GRAY); b=cv2.GaussianBlur(g,(5,5),0); cv2.threshold(b,0,255,8); cv2.connectedComponents(b,8); T.append((time.perf_counter()-t)*1000)
    R['samp'][name]=dict(mmpp=s,det04=det['0.4'],det01=det['0.1'],err=float(np.mean(err)) if err else None,ms=float(np.median(T)))
    crop=full[int(h*.2):int(h*.45),int(w*.18):int(w*.38)]
    tiles.append(label(cv2.resize(crop,(360,340),interpolation=cv2.INTER_NEAREST),name))
save('sampling.png',np.hstack(tiles))
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
