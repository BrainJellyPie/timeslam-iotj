"""The period is known only to within a week: seven empty days before and after it are open to every segment. Sequential matching with the order, one anchor and 2 % anchors (Time-SLAM: run_rob4.py, conditions pad and pad1)."""
import sys, json, time, os, numpy as np
from exp import *; import baselines as B_
G = json.load(open('results_ts/tuned.json')); part, nparts, pad = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); fn = f'results_ts/pad_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('net', 'rep', 'a', 'pad', 'm')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a')
for r, n, a in [j for i, j in enumerate((r, n, a) for r in range(8) for n in ORDER for a in (.02, 1)) if i % nparts == part]:
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; segs = anchors([dict(q, t=q['t'] + pad * per) for q in segs0], 100 * ORDER.index(n) + r, a); T2 = T + 2 * pad * per; tr = np.array([q['t'] for q in segs]); fr = np.array([not q['a'] for q in segs])
    for m in ('greedy+',):
        if (n, r, a, pad, m) in done: continue
        t = time.time(); x = B_.greedy(segs, T2, N, per, True, **G[m]); sh = int(np.median((x - tr)[fr])); d = dict(net=n, rep=r, a=a, pad=pad, m=m, K=len(segs), shift=sh, rel=float((np.abs(x - tr - sh)[fr] <= 1).mean()), sec=round(time.time() - t, 1), **metrics(segs, x, per)); out.write(json.dumps(d) + '\n'); out.flush(); print(n, r, a, m, round(d['acc'], 3), 'after a common shift', round(d['rel'], 3), sh, d['sec'], flush=True)
print('ALL DONE', flush=True)
