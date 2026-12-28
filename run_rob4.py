"""Changed conditions with the complete method: segments, gaps, nodes, reboot patterns, noise, drift, clock rate, age of the record, limits of the period. 2 % anchors."""
import sys, time, os
import exp; from conditions import *
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/v4/rob_{part}.jsonl'; os.makedirs('results_ts/v4', exist_ok=True); done = todo(fn, ('net', 'rep', 'f', 'x')); out = open(fn, 'a'); N3 = ORDER[:3]
S = {'uptime': [12, 18, 24, 72], 'downtime': [2, 24, 48], 'nodes': [2, 4, 8], 'day': [1], 'common': [.5, 1], 'noise': [.25, .5, 1., 2.], 'drift': [2., 4.], 'law': ['lognormal', 'mix'], 'rate': [.01, .02]}
jobs = [(r, n, f, x) for f, xs in S.items() for x in xs for r in range(3) for n in N3] + [(r, n, 'lag', x) for r in range(8) for n in N3 for x in (90, 180)] + [(r, n, 'pad', 7) for r in range(8) for n in ORDER] + [(r, n, 'pad1', 7) for r in range(8) for n in ORDER]
if len(sys.argv) > 3: jobs = [j for j in jobs if j[2] in sys.argv[3].split(',')]
for r, n, f, x in [j for i, j in enumerate(jobs) if i % nparts == part]:
    if tuple(json.dumps(v) for v in (n, r, f, x)) in done: continue
    kw, sim = {}, {}
    if f == 'uptime': sim = dict(up_h=x, min_h=min(6, x / 3))
    if f == 'downtime': sim = dict(down_h=x)
    if f == 'nodes': kw = dict(N=x)
    if f == 'law': sim = dict(up='lognormal', down=x)
    if f == 'lag':
        z = older(n, r, x)
        if z is None: continue
        segs0, T, N, h0, hy, Z = z; per = hy['per_day']; P = None
    else: segs0, T, N, h0, hy, Z, P = exp.case(n, r, sim=sim, **kw); per = hy['per_day']
    rng = np.random.default_rng(31 * r + 7)
    if f in ('day', 'common'): segs0 = structured(Z, 7000 + r, per, h0, f, x)
    if f == 'noise':
        for q in segs0: q['y'] = q['y'] + rng.normal(size=q['y'].shape) * np.sqrt(hy['Se']) * x
    if f == 'drift':
        D = np.cumsum(rng.normal(size=(T, N, hy['C'])), 0) / np.sqrt(T) * np.sqrt(hy['Se']) * x
        for q in segs0: q['y'] = q['y'] + D[q['t']:q['t'] + q['L'], q['n']]
    if f == 'rate':
        for q in segs0:
            g = 1 + rng.uniform(-x, x); s = q['t'] + np.arange(q['L']) * g; s = np.clip(s, 0, T - 1); a = np.floor(s).astype(int); b = np.minimum(a + 1, T - 1); w = (s - a)[:, None]; q['y'] = Z[a, q['n']] * (1 - w) + Z[b, q['n']] * w
    ex = None
    if P is not None: hy, ex = adapt(hy, segs0, P, FLOOR); ex = float(np.max(np.where(ex > FLOOR, ex, 0)))
    if f in ('pad', 'pad1'): segs0 = [dict(q, t=q['t'] + x * per) for q in segs0]; T = T + 2 * x * per
    segs = anchors(segs0, seed_of(n, r), 1 if f == 'pad1' else .02); t = time.time(); y = timeslam(Problem(segs, T, N, h0, hy)); s = y['all_starts']; fr = [i for i, q in enumerate(segs) if not q['a']]
    d = dict(net=n, rep=r, f=f, x=x, m='Time-SLAM', K=len(segs), excess=ex, agree=y['agree'], moved=y['moved'], sec=round(time.time() - t, 1), acc3=metrics(segs, y['starts'], per, 3.)['acc'], **metrics(segs, y['starts'], per)); out.write(json.dumps(d) + '\n'); out.flush(); print(f, x, n, r, 'excess', ex, round(d['acc'], 3), d['sec'], flush=True)
print('ALL DONE', flush=True)
