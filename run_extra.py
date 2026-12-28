"""The two strongest comparison methods with the order when the reboots follow a structure (conditions.py). 2 % anchors. arguments: part, parts, struct. Time-SLAM: run_rob4.py."""
import sys, json, time, os, numpy as np
from conditions import *; import exp, baselines as B_
G = json.load(open('results_ts/tuned.json')); part, nparts, what = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; fn = f'results_ts/extra_{what}_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'f', 'x', 'm')); out = open(fn, 'a')
for r, n, f, x in [j for i, j in enumerate((r, n, f, x) for r in range(3) for n in ORDER[:3] for f, x in (('day', 1), ('common', .5), ('common', 1))) if i % nparts == part]:
    _, T, N, h0, hy, Z, P = exp.case(n, r); per = hy['per_day']; segs0 = structured(Z, 7000 + r, per, h0, f, x); segs = anchors(segs0, seed_of(n, r), .02)
    for m in ('greedy+', 'mst+'):
        if tuple(json.dumps(v) for v in (n, r, f, x, m)) in done: continue
        t = time.time(); z = B_.greedy(segs, T, N, per, True, **G[m]) if m == 'greedy+' else B_.mst(segs, T, N, *B_.pairs(segs0, per, **G[m]), True)
        d = dict(net=n, rep=r, f=f, x=x, m=m, K=len(segs), sec=round(time.time() - t, 1), **metrics(segs, z, per), acc3=metrics(segs, z, per, 3.)['acc']); out.write(json.dumps(d) + '\n'); out.flush(); print(n, r, f, x, m, round(d['acc'], 3), flush=True)
print('ALL DONE', flush=True)
