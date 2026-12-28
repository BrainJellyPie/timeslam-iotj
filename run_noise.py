"""Noise estimated from the undated segments, and Time-SLAM with and without the noise check, in the development cases with added white noise. arguments: part, parts, dev."""
import sys, json, time, os, numpy as np
from exp import *; from devcases import devcase, devanchors, CASES; from noise_check import adapt
part, nparts, what = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; FL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.; fn = f'results_ts/noise_{what}_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('net', 'rep', 'x', 'm')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a')
jobs = [(x, 'dev', c) for x in (0, .5, 1., 2.) for c in range(8)]
for x, n, r in [j for i, j in enumerate(jobs) if i % nparts == part]:
    segs0, T, N, h0, hy, Z, P = devcase(r)
    per = hy['per_day']; rng = np.random.default_rng(31 * r + 7)
    if x: segs0 = [dict(q, y=q['y'] + rng.normal(size=q['y'].shape) * np.sqrt(hy['Se']) * x) for q in segs0]
    segs = devanchors(segs0, r, .02); h2, s = adapt(hy, segs0, P, FL)
    for m, h in (('as recorded', hy), ('updated', h2)):
        if (n, r, x, m) in done: continue
        t = time.time(); y = timeslam(Problem(segs, T, N, h0, h)); d = dict(net=n, rep=r, x=x, m=m, K=len(segs), s=[round(float(v), 3) for v in s], agreed=len(y['evidences']) == 2, sec=round(time.time() - t, 1), **metrics(segs, y['starts'], per), acc3=metrics(segs, y['starts'], per, 3.)['acc']); out.write(json.dumps(d) + '\n'); out.flush(); print(n, r, x, m, d['s'], round(d['acc'], 3), flush=True)
print('ALL DONE', flush=True)
