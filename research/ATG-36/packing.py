"""Classical iid flag obstruction. All comparisons use centered integer scores."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json


def audit(m):
    n = m['L']
    w = m['weights']
    if n<=1 or len(w)!=n or any(len(row)!=n for row in w):
        raise ValueError('invalid score model')
    rows = [[n*y-sum(row) for y in row] for row in w]
    skew_tests = []
    for row in rows:
        v = sum(y*y for y in row)
        t = sum(y**3 for y in row)
        if v<=0:
            raise ValueError('zero variance')
        skew_tests.append(t>0 and n*t*t>=v**3)
    pairs = list(combinations(rows,2))
    obtuse = sum(sum(x*y for x,y in zip(a,b))<0 for a,b in pairs)
    return dict(seed=m['seed'],rows=n,skew_at_least_one=sum(skew_tests),
                obtuse=obtuse,pairs=len(pairs),
                exp_H_lower_B32=str(n-F(len(pairs),256)) if obtuse==len(pairs) else None,
                all_scales_impossible=any(skew_tests))


def run():
    data = json.loads(Path(__file__).with_name('inputs.json').read_text())
    return [audit(m) for m in data['models']]


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,indent=2))
