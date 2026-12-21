"""Task 1: make the 30 grading images for approach A (plain) and B (enhanced + zoomed), and a blank CSV."""
import cv2, numpy as np, os, csv
import sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,'../common')
from common import *
D=['ok','missing','broken','wrong']; rng=np.random.default_rng(7)
os.makedirs('grading/A_plain',exist_ok=True); os.makedirs('grading/B_enhanced',exist_ok=True)
def enhance(img):
    """Approach B: equalise brightness only (keeps colour), then 1.5x zoom. The human still decides."""
    lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB); lab[...,0]=cv2.equalizeHist(lab[...,0])
    return cv2.resize(cv2.cvtColor(lab,cv2.COLOR_LAB2BGR),None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
for i in range(30):
    d=D[int(rng.integers(4))]; col=['white','yellow','pink'][i%3]
    crop=strip(d,col,900+i)[0][150:1020,150:1450]
    cv2.imwrite(f'grading/A_plain/S{i+1:02d}_{col}.jpg',cv2.resize(crop,(900,602),interpolation=cv2.INTER_AREA))
    cv2.imwrite(f'grading/B_enhanced/S{i+1:02d}_{col}.jpg',enhance(cv2.resize(crop,(900,602),interpolation=cv2.INTER_AREA)),[cv2.IMWRITE_JPEG_QUALITY,75])
for m in 'AB':
    with open(f'grading/sheet_{m}.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['strip','E1R1','E1R2','E2R1','E2R2','E3R1','E3R2'])
        for i in range(30): w.writerow([f'S{i+1:02d}']+['']*6)

# join into pages of 6 strips (keeps the repository under 100 files)
import glob, shutil
for folder in ('A_plain','B_enhanced'):
    files=sorted(glob.glob(f'grading/{folder}/S*.jpg'))
    for p in range(5):
        tiles=[]
        for f in files[p*6:p*6+6]:
            t=cv2.resize(cv2.imread(f),(900,602),interpolation=cv2.INTER_AREA)
            cv2.putText(t,os.path.basename(f)[:-4],(12,30),0,0.9,(255,255,255),2)
            tiles.append(t)
        page=np.vstack([np.hstack(tiles[i:i+2]) for i in (0,2,4)])
        cv2.imwrite(f'grading/{folder}_page{p+1}.jpg',page,[cv2.IMWRITE_JPEG_QUALITY,85])
    shutil.rmtree(f'grading/{folder}')
