"""ITA0513 Assignment 1 - blister-pack inspection, experiments on SIMULATED strips.
Run: python cv_assignment1.py  (writes fig/*.png and results.json)"""
import cv2, numpy as np, json, time, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.makedirs('fig', exist_ok=True)
R = {}
MMPP = 0.075                      # 1600 px over 120 mm
COL = {'white':(225,228,230),'yellow':(60,215,240),'pink':(170,150,240)}  # BGR
CLASSES = ['ok','missing','broken','wrong']
def px(mm, s=MMPP): return int(round(mm/s))

def strip(defect='ok', colour='white', seed=0, glare=True, gain=1.0, extra=None):
    """Render a 90x60 mm strip with 10 tablets; returns (BGR image, tablet centres, bad index)."""
    rng = np.random.default_rng(seed)
    img = np.full((1200,1600,3), 45, np.float32)
    x0,y0 = px(15),px(15)
    img[y0:y0+px(60), x0:x0+px(90)] = (150,150,148)        # foil
    centres = [(x0+px(11+17*c), y0+px(17+26*r)) for r in range(2) for c in range(5)]
    bad = int(rng.integers(10))
    for i,(cx,cy) in enumerate(centres):
        cx += int(rng.integers(-8,9)); cy += int(rng.integers(-8,9)); centres[i]=(cx,cy)
        cv2.circle(img,(cx,cy),px(5),(120,120,118),-1)     # pocket
        d = defect if i==bad else 'ok'
        if d=='missing': continue
        c = COL[colour]
        if d=='wrong': c = COL[[k for k in COL if k!=colour][seed%2]]
        cv2.circle(img,(cx,cy),px(4),c,-1,cv2.LINE_AA)
        if d=='broken':
            a = rng.uniform(0,6.28); r=px(rng.uniform(1.6,2.6))
            cv2.circle(img,(int(cx+px(4)*np.cos(a)),int(cy+px(4)*np.sin(a))),r,(120,120,118),-1)
    if glare:
        for _ in range(3):
            m = np.zeros(img.shape[:2],np.float32)
            cv2.circle(m,(int(rng.integers(x0,x0+px(90))),int(rng.integers(y0,y0+px(60)))),int(rng.integers(20,45)),1,-1)
            img += cv2.GaussianBlur(m,(0,0),12)[...,None]*60
    if extra: extra(img, centres, bad)
    img = img*gain + rng.normal(0,2.0,img.shape)
    return np.clip(img,0,255).astype(np.uint8), centres, bad

def save(name, img): cv2.imwrite('fig/'+name, img)
def small(i,w=520): return cv2.resize(i,(w,int(i.shape[0]*w/i.shape[1])),interpolation=cv2.INTER_AREA)
def label(i,t):
    i=i.copy(); cv2.rectangle(i,(0,0),(i.shape[1],28),(0,0,0),-1)
    cv2.putText(i,t,(8,20),0,0.6,(255,255,255),1,cv2.LINE_AA); return i

save('samples.png', np.hstack([label(small(strip(d,'yellow',3)[0],400),d) for d in CLASSES]))

# ---------- dataset ----------
def dataset(n, seed0, **kw):
    out=[]
    for k in range(n):
        d=CLASSES[k%4]; col=list(COL)[(k//4)%3]
        img,c,b=strip(d,col,seed0+k,**kw); out.append((img,d,col,c,b))
    return out
train, test = dataset(120,1000), dataset(120,5000)

# ---------- pipeline depths ----------
def low(img, col):
    """A: pixel-only rule, count dark pixels inside the strip."""
    g=cv2.cvtColor(cv2.GaussianBlur(img,(5,5),0),cv2.COLOR_BGR2GRAY)
    return int((g[200:1000,200:1400]<135).sum())
def feats(img, col):
    """B/C: locate 10 pockets, measure tablet area fraction and LAB difference per pocket."""
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB).astype(np.float32)
    ref=cv2.cvtColor(np.uint8([[COL[col]]]),cv2.COLOR_BGR2LAB)[0,0].astype(np.float32)
    circles=cv2.HoughCircles(cv2.GaussianBlur(g,(9,9),2),cv2.HOUGH_GRADIENT,1.2,150,param1=60,param2=18,minRadius=50,maxRadius=72)
    found = [] if circles is None else circles[0]
    F=[]
    for r in range(2):
        for c in range(5):
            gx,gy=200+px(11+17*c),200+px(17+26*r)
            near=[p for p in found if np.hypot(p[0]-gx,p[1]-gy)<40]
            cx,cy=(int(near[0][0]),int(near[0][1])) if near else (gx,gy)
            roi=lab[cy-60:cy+60,cx-60:cx+60]
            m=np.zeros((120,120),np.uint8); cv2.circle(m,(60,60),51,1,-1)
            dab=np.linalg.norm(roi[...,1:]-ref[1:],axis=2)
            tab=((dab<12)&(np.abs(roi[...,0]-ref[0])<45)&(m>0))
            frac=tab.sum()/m.sum()
            med=np.median(roi[m>0],axis=0)
            F.append([frac, np.linalg.norm(med[1:]-ref[1:])/40, abs(med[0]-ref[0])/100])
    return np.array(F,np.float32)
def rule(F):
    i=int(np.argmin(F[:,0])); f=F[i]
    if F[:,1].max()>0.4 and F[int(F[:,1].argmax()),2]<0.6: return 'wrong'
    if f[0]<0.3: return 'missing'
    if f[0]<0.88: return 'broken'
    return 'ok'
def worst(F):
    a=F[np.argmin(F[:,0])]; b=F[np.argmax(F[:,1])]
    return np.r_[a,b].astype(np.float32)

# thresholds / classifier fitted on the TRAIN set only
vals=np.array([low(x[0],x[2]) for x in train]); y=np.array([x[1]!='ok' for x in train])
TH=max(np.unique(vals),key=lambda t:((vals>t)==y).mean())
Xtr=np.array([worst(feats(x[0],x[2])) for x in train]); ytr=np.array([CLASSES.index(x[1]) for x in train],np.int32)
svm=cv2.ml.SVM_create(); svm.setKernel(cv2.ml.SVM_RBF); svm.setC(100); svm.setGamma(1.0); svm.train(Xtr,cv2.ml.ROW_SAMPLE,ytr)

def evaluate(data, kind):
    pred=[]; t0=time.perf_counter()
    for img,d,col,_,_ in data:
        if kind=='A': pred.append('defect' if low(img,col)>TH else 'ok')
        elif kind=='B': pred.append(rule(feats(img,col)))
        else: pred.append(CLASSES[int(svm.predict(worst(feats(img,col))[None])[1][0,0])])
    ms=(time.perf_counter()-t0)/len(data)*1000
    truth=[x[1] for x in data]
    binary=np.mean([(p!='ok')==(t!='ok') for p,t in zip(pred,truth)])
    nd=sum(t!='ok' for t in truth)
    esc=sum(p=='ok' and t!='ok' for p,t in zip(pred,truth))/nd
    fr=sum(p!='ok' and t=='ok' for p,t in zip(pred,truth))/(len(truth)-nd)
    mc=None if kind=='A' else float(np.mean([p==t for p,t in zip(pred,truth)]))
    return dict(acc=float(binary),multi=mc,escape=float(esc),false_reject=float(fr),ms=ms),pred
R['depth']={}
for name,kw in [('normal',{}),('dim x0.75',{'gain':0.75})]:
    data=test if name=='normal' else dataset(120,5000,**kw)
    R['depth'][name]={k:evaluate(data,k)[0] for k in 'ABC'}
_,pc=evaluate(test,'C')
cm=np.zeros((4,4),int)
for p,x in zip(pc,test): cm[CLASSES.index(x[1]),CLASSES.index(p)]+=1
R['cm']=cm.tolist()
# unseen defect type (black print smudge)
def smudge(img,c,b): cv2.ellipse(img,c[b],(14,7),30,0,360,(30,30,30),-1)
un=[(strip('ok','white',8000+k,extra=smudge)[0],'broken','white',0,0) for k in range(30)]
R['unseen_rule_escape']=evaluate(un+test[:4],'B')[1][:30].count('ok')/30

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
plt.tight_layout(); plt.savefig('fig/colour.png',dpi=150); plt.close()
a=np.uint8([[250]]); b=np.uint8([[10]]); R['overflow']=[int(cv2.add(a,b)[0,0]),int((a+b)[0,0])]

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

# ---------- sensors ----------
base,_,_=strip('ok','white',42,glare=False)
def blur(img,mm):
    k=max(1,px(mm)); return cv2.filter2D(img,-1,np.ones((k,1),np.float32)/k)
def skew(img,readout_ms,v=400):
    out=img.copy(); H=img.shape[0]
    for r in range(H):
        s=px(v*readout_ms/1000*r/H); out[r]=np.roll(img[r],s,axis=0)
    return out
line=np.vstack([base[r:r+1] for r in range(base.shape[0])])
nosync=cv2.resize(line,(1600,int(1200/1.1)))
nosync=cv2.copyMakeBorder(nosync,0,1200-nosync.shape[0],0,0,cv2.BORDER_CONSTANT)
save('sensors.png',np.hstack([label(small(i,400),t) for i,t in [(blur(base,1.6),'A: 4 ms blur'),(skew(base,30),'A: rolling skew 30 ms'),(blur(base,0.04),'B: global + 0.1 ms strobe'),(nosync,'C: belt +10%, no sync')]]))
def pinimg(exp_ms,mmpp=MMPP,dmm=0.4,v=400):
    """contrast left in a dark pin-hole after motion blur, % of original"""
    s=0.005; n=int(4/s); a=np.zeros((n,n),np.float32); cv2.circle(a,(n//2,n//2),int(dmm/2/s),1,-1)
    k=max(1,int(v*exp_ms/1000/s)); a=cv2.filter2D(a,-1,np.ones((k,1),np.float32)/k)
    q=cv2.resize(a,(int(4/mmpp),)*2,interpolation=cv2.INTER_AREA); return float(q.max())*100
R['blur']={str(e):[400*e/1000,pinimg(e)] for e in (0.1,1,4)}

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

# ---------- task 10 ----------
R['t10']={}
for k,(mmpp,exp) in {'A retain':(0.075,0.1),'B modify':(120/4096,0.05),'C redesign':(120/4096,0.04)}.items():
    R['t10'][k]=dict(mmpp=mmpp,px=0.1/mmpp,blur=800*exp/1000,contrast=pinimg(exp,mmpp,0.1,800))
json.dump(R,open('results.json','w'),indent=1,default=float)
