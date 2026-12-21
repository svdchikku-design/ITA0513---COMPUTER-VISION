"""Task 1: Cohen's kappa. Fill grading/sheet_A.csv and sheet_B.csv with O/M/B/W, then run: python kappa.py"""
import csv, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
def kappa(a,b):
    n=len(a); po=sum(x==y for x,y in zip(a,b))/n
    pe=sum(a.count(k)*b.count(k) for k in set(a+b))/n**2
    return 1.0 if pe==1 else (po-pe)/(1-pe)
PAIRS=[('E1R1','E2R1'),('E1R1','E3R1'),('E2R1','E3R1'),('E1R1','E1R2'),('E2R1','E2R2'),('E3R1','E3R2')]
for m in 'AB':
    rows=list(csv.DictReader(open(f'grading/sheet_{m}.csv')))
    print('Approach',m)
    for p,q in PAIRS:
        a=[r[p].strip().upper() for r in rows]; b=[r[q].strip().upper() for r in rows]
        if all(x in ('O','M','B','W') for x in a+b): print(f'  {p} vs {q}: kappa = {kappa(a,b):.3f}')
        else: print(f'  {p} vs {q}: not filled yet')
