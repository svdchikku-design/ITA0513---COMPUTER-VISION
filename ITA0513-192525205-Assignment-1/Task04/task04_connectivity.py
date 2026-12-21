"""Task 4: connectivity (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
# ---------- connectivity ----------
def m_label(b):
    """m-adjacency labelling (BFS). A diagonal link is used only if no shared 4-neighbour exists."""
    H,W=b.shape; lab=np.zeros((H,W),int); n=0
    for y,x in zip(*np.nonzero(b)):
        if lab[y,x]: continue
        n+=1; lab[y,x]=n; st=[(y,x)]
        while st:
            cy,cx=st.pop()
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    ny,nx=cy+dy,cx+dx
                    if (dy or dx) and 0<=ny<H and 0<=nx<W and b[ny,nx] and not lab[ny,nx]:
                        if dy and dx and (b[cy,nx] or b[ny,cx]): continue
                        lab[ny,nx]=n; st.append((ny,nx))
    return n,lab
def count(b,k): return (cv2.connectedComponents(b,connectivity=k)[0]-1) if k in(4,8) else m_label(b)[0]
def pat(rows): return np.array([[int(c) for c in r] for r in rows],np.uint8)*255
pats={'Diagonal line':pat(['1000','0100','0010','0001']),'L-corner':pat(['1100','0100','0000','0000']),
 'Checkerboard':pat(['1010','0101','1010','0101']),'Two squares, corner touch':pat(['1100','1100','0011','0011']),
 'Ring (diamond)':pat(['00100','01010','10001','01010','00100'])}
R['patterns']={k:[count(v,4),count(v,8),count(v,'m')] for k,v in pats.items()}
rows=[]
for k in range(10):
    miss=k%3==0
    img,c,_=strip('missing' if miss else 'ok','white',300+k,glare=False)
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    b=cv2.morphologyEx((g>185).astype(np.uint8)*255,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    sm=cv2.resize(b,(800,600),interpolation=cv2.INTER_NEAREST)
    r=[9 if miss else 10]; T=[]
    for kk in (4,8,'m'):
        t=time.perf_counter(); r.append(count(sm,kk)); T.append((time.perf_counter()-t)*1000)
    rows.append(r+T)
rows=np.array(rows); R['conn']=rows[:,:4].astype(int).tolist(); R['conn_ms']=rows[:,4:].mean(0).tolist()
n,lab=m_label(sm)
vis=cv2.applyColorMap((lab*23%255).astype(np.uint8),cv2.COLORMAP_HSV); vis[lab==0]=0
save('labels.png',np.hstack([label(cv2.resize(cv2.cvtColor(sm,cv2.COLOR_GRAY2BGR),(400,300)),'threshold'),label(cv2.resize(vis,(400,300),interpolation=cv2.INTER_NEAREST),f'm-labels: {n}')]))
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
