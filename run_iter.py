"""Sequential matching with repeated replacement on the test cases (one anchor to 10 %), and on the development cases."""
import sys, time, os
from exp import *; import baselines as B_, json; from iterdd import iterate; from devcases import devcase, devanchors
G = json.load(open('results_ts/tuned.json'))['greedy+']; out = open('results_ts/iter.jsonl', 'w')
for n, r, a in [('dev', c, a) for a in (.02, .10) for c in range(8)] + [(n, r, a) for r in range(8) for n in ORDER for a in (1, .01, .02, .05, .10)]:
    if n == 'dev': segs0, T, N, h0, hy, Z, P = devcase(r); segs = devanchors(segs0, r, a)
    else: segs0, T, N, h0, hy, Z, P = case(n, r); segs = anchors(segs0, 100 * ORDER.index(n) + r, a)
    per = hy['per_day']; s0 = B_.greedy(segs, T, N, per, True, **G); s, k = iterate(segs, T, N, per, s0, **G); out.write(json.dumps(dict(net=n, rep=r, a=a, m='iter+', rounds=k, before=metrics(segs, s0, per)['acc'], **metrics(segs, s, per))) + '\n'); out.flush(); print(n, r, a, round(metrics(segs, s0, per)['acc'], 3), '->', round(metrics(segs, s, per)['acc'], 3), k, flush=True)
print('ALL DONE', flush=True)
