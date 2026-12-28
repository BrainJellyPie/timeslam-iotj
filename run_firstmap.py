"""First candidate map in the cases with the second random anchor, for the comparison with the chosen map."""
import sys, os, glob
from exp3 import *; import ts4; from ts4 import *
fn = 'results_ts/firstmap.jsonl'; done = todo(fn, ('net', 'rep')); out = open(fn, 'a'); A = {}
for f in sorted(glob.glob('results_ts/one_*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r['m'] == 'Time-SLAM' and r['d'] == 1: A[r['net'], r['rep']] = r
from exp3 import case
for (n, r), o in sorted(A.items()):
    if o['agree'] >= .95 or (json.dumps(n), json.dumps(r)) in done: continue
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; k = int(np.random.default_rng(90000 + seed_of(n, r)).permutation(len(segs0))[0]); q = [i for i in np.random.default_rng(95000 + seed_of(n, r)).permutation(len(segs0)) if i != k][0]; segs = [dict(u, a=i == q) for i, u in enumerate(segs0)]
    x = solve(Problem(segs, T, N, h0, hy), seed=0, keep_post=False, raw=True, **HYP[0]); a = metrics(segs, x['starts'], per)['acc']; out.write(json.dumps(dict(net=n, rep=r, first=a, acc=o['acc'], agree=o['agree'])) + '\n'); out.flush(); print(n, r, round(a, 3), round(o['acc'], 3), flush=True)
print('ALL DONE', flush=True)
