"""Added white noise without the noise check: Time-SLAM keeps the parameters of the commissioning record. 2 % anchors, three networks, three test periods."""
import sys, json, time, os, numpy as np
from exp import *; from ts4 import timeslam4
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/robust_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('net', 'rep', 'f', 'x')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a')
for r, n, f, x in [j for i, j in enumerate((r, n, 'noise', x) for r in range(3) for n in ORDER[:3] for x in (.25, .5, 1., 2.)) if i % nparts == part]:
    if (n, r, f, x) in done: continue
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; rng = np.random.default_rng(31 * r + 7)
    for q in segs0: q['y'] = q['y'] + rng.normal(size=q['y'].shape) * np.sqrt(hy['Se']) * x            # in units of the residual spread between nodes; unknown to the model
    segs = anchors(segs0, 100 * ORDER.index(n) + r, .02); t = time.time(); z = timeslam4(Problem(segs, T, N, h0, hy)); d = dict(net=n, rep=r, f=f, x=x, K=len(segs), agree=z['agree'], candidates=len(z['tags']), sec=round(time.time() - t, 1), **metrics(segs, z['starts'], per)); out.write(json.dumps(d) + '\n'); out.flush(); print(n, r, x, '%.3f' % d['acc'], d['sec'], flush=True)
print('ALL DONE', flush=True)
