"""Task 1: inspection approaches (simulated data)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'common'))
os.chdir(here); os.makedirs('outputs', exist_ok=True)
from common import *
# Task 1: approach C (automated) is run here; approaches A and B use the grading images made by grading.py
r, pred = evaluate(test, 'C')
R['C_automated'] = r
# unseen defect type (black print smudge) against the rule-based system
def smudge(img, c, b): cv2.ellipse(img, c[b], (14,7), 30, 0, 360, (30,30,30), -1)
un = [(strip('ok','white',8000+k,extra=smudge)[0],'broken','white',0,0) for k in range(30)]
R['unseen_rule_escape'] = evaluate(un+test[:4], 'B')[1][:30].count('ok')/30
json.dump(R, open('outputs/results.json','w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
