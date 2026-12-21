"""Task 2: pipeline depths (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
save('samples.png', np.hstack([label(small(strip(d,'yellow',3)[0],400),d) for d in CLASSES]))
R['depth']={}
for name,kw in [('normal',{}),('dim x0.75',{'gain':0.75})]:
    data=test if name=='normal' else dataset(120,5000,**kw)
    R['depth'][name]={k:evaluate(data,k)[0] for k in 'ABC'}
_,pc=evaluate(test,'C')
cm=np.zeros((4,4),int)
for p,x in zip(pc,test): cm[CLASSES.index(x[1]),CLASSES.index(p)]+=1
R['cm']=cm.tolist()
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
