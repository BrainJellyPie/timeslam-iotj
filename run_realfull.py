"""All candidate maps on the real reboots, first anchor of every Lausanne and Brussels period."""
import sys, time, os
from real2 import *; from ts4 import timeslam4; import json
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/realfull_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('src', 'w')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a')
for src, w in [j for i, j in enumerate((s, w) for s in ('Lausanne', 'Brussels') for w in range(6)) if i % nparts == part]:
    if (src, w) in done: continue
    segs0, T, N, h0, hy, P, allb = problem(w, src, 0); segs = draw(segs0, w, 0); t = time.time(); x = timeslam4(Problem(segs, T, N, h0, hy)); z = np.load(f'results_ts/real2/{src}_0_{w}_0.npz'); e = err(segs, x['starts']); e0 = err(segs, z['est']); d = dict(src=src, w=w, acc=float(np.mean(e <= 15)), before=float(np.mean(e0 <= 15)), acc1=float(np.mean(e <= 60)), before1=float(np.mean(e0 <= 60)), agree=x['agree'], moved=x['moved'], tag=x['tags'][x['pick']], accs=[round(float(np.mean(err(segs, s) <= 15)), 3) for s in x['all_starts']], ev=[round(float(v)) for v in x['evidences']], sec=round(time.time() - t)); out.write(json.dumps(d) + '\n'); out.flush(); print(d, flush=True)
print('ALL DONE', flush=True)
