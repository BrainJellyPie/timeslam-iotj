"""One part taken away at a time, complete method, all eight test periods, 2 % anchors and one anchor."""
import sys, time, os
from exp3 import *
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/v4/abl_{part}.jsonl'; os.makedirs('results_ts/v4', exist_ok=True); ONLY = sys.argv[3:]; done = todo(fn, ('net', 'rep', 'a', 'v')); out = open(fn, 'a')
for a, r, n in [j for i, j in enumerate((a, r, n) for R in (range(4), range(4, 8)) for a in (1, .02) for r in R for n in ORDER) if i % nparts == part]:
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; segs = anchors(segs0, seed_of(n, r), a); pb = Problem(segs, T, N, h0, hy)
    for v, f in {'no joint map': lambda: solve(pb, joint=False, keep_post=False), 'one map': lambda: solve(pb, **HYP[3], keep_post=False), 'no order': lambda: timeslam(pb, order=False)}.items():
        if tuple(json.dumps(x) for x in (n, r, a, v)) in done: continue
        t = time.time(); x = f(); d = dict(net=n, rep=r, a=a, v=v, sec=round(time.time() - t, 1), rounds=x.get('iters', 0), **metrics(segs, x['starts'], per)); out.write(json.dumps(d) + '\n'); out.flush(); print(a, n, r, v, round(d['acc'], 3), d['sec'], flush=True)
print('ALL DONE', flush=True)
