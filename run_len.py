"""Shorter commissioning records: the last 3, 7 or 14 days of the record of the main setting. 2 % anchors, three networks, three test periods."""
import sys, time, os
from exp3 import *; import exp
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/len_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'x')); out = open(fn, 'a')
for r, n, x in [j for i, j in enumerate((r, n, x) for r in range(3) for n in ORDER[:3] for x in (3, 7, 14)) if i % nparts == part]:
    if tuple(json.dumps(v) for v in (n, r, x)) in done: continue
    segs0, T, N, h1, hy, Z, P = exp.case(n, r); per = hy['per_day']; raw = (P * hy['sd'] + hy['mu'])[-x * per:]; h0 = (h1 - x * per) % per; h2 = fit_hyper(raw, h0, per); Z2 = ((Z * hy['sd'] + hy['mu']) - h2['mu']) / h2['sd']; S = [dict(q, y=Z2[q['t']:q['t'] + q['L'], q['n']].copy()) for q in segs0]; h2, s = adapt(h2, S, (raw - h2['mu']) / h2['sd'], FLOOR); segs = anchors(S, seed_of(n, r), .02); t = time.time(); y = timeslam(Problem(segs, T, N, h1, h2)); d = dict(net=n, rep=r, x=x, m='Time-SLAM', excess=float(np.max(s)), sec=round(time.time() - t, 1), **metrics(segs, y['starts'], per)); out.write(json.dumps(d) + '\n'); out.flush(); print(n, r, x, np.round(s, 2).tolist(), round(d['acc'], 3), d['sec'], flush=True)
print('ALL DONE', flush=True)
