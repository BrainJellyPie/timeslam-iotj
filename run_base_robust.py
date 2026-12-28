"""The two strongest comparison methods in the stress tests.
Stress tests: one factor at a time around the main setting (36 h up, 8 h down, 16 or 12 nodes, 2 % anchors). Three replicates on Freiburg, Novi Sad and Beijing AQ."""
import sys, json, time, os, numpy as np
from exp import *; import baselines as B_
G = json.load(open('results_ts/tuned.json'))
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/base_robust_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('net', 'rep', 'f', 'x')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a'); jobs = []
S = {'uptime': [12, 18, 24, 72], 'downtime': [2, 24, 48], 'nodes': [2, 4, 8], 'noise': [.25, .5, 1., 2.], 'drift': [.5, 1., 2., 4.], 'law': ['lognormal', 'mix'], 'rate': [.005, .01, .02], 'sensor': ['T', 'RH']}
for r in range(3):
    for n in ('Freiburg', 'Novi Sad', 'Beijing AQ'):
        for f, xs in S.items():
            for x in xs:
                if f == 'sensor' and n != 'Freiburg': continue
                jobs.append((r, n, f, x))
for r, n, f, x in [j for i, j in enumerate(jobs) if i % nparts == part]:
    if (n, r, f, x) in done: continue
    kw, sim = {}, {}
    if f == 'uptime': sim = dict(up_h=x, min_h=min(6, x / 3))
    if f == 'downtime': sim = dict(down_h=x)
    if f == 'nodes': kw = dict(N=x)
    if f == 'law': sim = dict(up='lognormal', down=x)
    if f == 'sensor': kw = dict(var=[0] if x == 'T' else [1])
    segs0, T, N, h0, hy, Z, P = case(n, r, sim=sim, **kw); per = hy['per_day']; rng = np.random.default_rng(31 * r + 7)
    if f == 'noise':                                                      # white sensor noise, in units of the residual spread between nodes; unknown to the model
        for q in segs0: q['y'] = q['y'] + rng.normal(size=q['y'].shape) * np.sqrt(hy['Se']) * x
    if f == 'drift':                                                      # every node drifts as a random walk that reaches x times the residual spread after 45 days
        D = np.cumsum(rng.normal(size=(T, N, hy['C'])), 0) / np.sqrt(T) * np.sqrt(hy['Se']) * x
        for q in segs0: q['y'] = q['y'] + D[q['t']:q['t'] + q['L'], q['n']]
    if f == 'rate':                                                       # the oscillator of a segment runs fast or slow by up to x; readings are taken at stretched times
        for q in segs0:
            g = 1 + rng.uniform(-x, x); s = q['t'] + np.arange(q['L']) * g; s = np.clip(s, 0, T - 1); a = np.floor(s).astype(int); b = np.minimum(a + 1, T - 1); w = (s - a)[:, None]; q['y'] = Z[a, q['n']] * (1 - w) + Z[b, q['n']] * w
    segs = anchors(segs0, 100 * ORDER.index(n) + r, .02)
    for m in ('greedy+', 'mst+'):
        t = time.time(); z = B_.greedy(segs, T, N, per, True, **G[m]) if m == 'greedy+' else B_.mst(segs, T, N, *B_.pairs(segs0, per, **G[m]), True); out.write(json.dumps(dict(net=n, rep=r, f=f, x=x, m=m, K=len(segs), sec=round(time.time() - t, 1), **metrics(segs, z, per))) + '\n'); out.flush()
for r in range(3):
    for n in ORDER:
        segs0, T, N, h0, hy, Z, P = case(n, r, sim=dict(up_h=12, min_h=4, down_h=24)); per = hy['per_day']; segs = anchors(segs0, 100 * ORDER.index(n) + r, .02)
        if (n, r, 'hard', 0) in done or (r * 5 + ORDER.index(n)) % nparts != part: continue
        for m in ('greedy+', 'mst+'): z = B_.greedy(segs, T, N, per, True, **G[m]) if m == 'greedy+' else B_.mst(segs, T, N, *B_.pairs(segs0, per, **G[m]), True); out.write(json.dumps(dict(net=n, rep=r, f='hard', x=0, m=m, K=len(segs), sec=0, **metrics(segs, z, per))) + '\n'); out.flush()
print('ALL DONE', flush=True)
