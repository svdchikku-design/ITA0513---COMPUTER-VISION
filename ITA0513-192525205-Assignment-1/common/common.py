"""Shared code: simulated strip renderer, dataset, features, classifier. All images are SIMULATED."""
import cv2, numpy as np, json, time, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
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

def save(name, img): cv2.imwrite('outputs/'+name, img)
def small(i,w=520): return cv2.resize(i,(w,int(i.shape[0]*w/i.shape[1])),interpolation=cv2.INTER_AREA)
def label(i,t):
    i=i.copy(); cv2.rectangle(i,(0,0),(i.shape[1],28),(0,0,0),-1)
    cv2.putText(i,t,(8,20),0,0.6,(255,255,255),1,cv2.LINE_AA); return i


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
def blur(img,mm):
    k=max(1,px(mm)); return cv2.filter2D(img,-1,np.ones((k,1),np.float32)/k)
def pinimg(exp_ms,mmpp=MMPP,dmm=0.4,v=400):
    """contrast left in a dark pin-hole after motion blur, % of original"""
    s=0.005; n=int(4/s); a=np.zeros((n,n),np.float32); cv2.circle(a,(n//2,n//2),int(dmm/2/s),1,-1)
    k=max(1,int(v*exp_ms/1000/s)); a=cv2.filter2D(a,-1,np.ones((k,1),np.float32)/k)
    q=cv2.resize(a,(int(4/mmpp),)*2,interpolation=cv2.INTER_AREA); return float(q.max())*100
base,_,_=strip('ok','white',42,glare=False)
