"""The Lausanne archive in one piece with one known start, a random segment of at most three days. arguments: part, parts, number of draws, days of uncertainty of the limits."""
import sys, json, time, os
from real3 import *; import baselines as B_, core, ts4
part, nparts, nd, pad = [int(x) for x in sys.argv[1:5]]; fn = f'results_ts/real3s_{pad}_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('d', 'm')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a'); G = json.load(open('results_ts/tuned.json')); os.makedirs('results_ts/real3', exist_ok=True)
segs0, T, N, h0, hy, P, inf = archive(nodes_most=99); per, st = inf['per'], inf['step']
if pad: o = pad * per; segs0 = [dict(q, t=q['t'] + o, s=q['s'] + o, back=q['back'] + o) for q in segs0]; T += 2 * o
print('segments', len(segs0), 'nodes', N, 'steps', T, flush=True); PR = None; err = lambda sg, z: np.array([abs(z[i] - q['s']) * st for i, q in enumerate(sg) if not q['a']])
for d in range(nd):
    if d % nparts != part: continue
    c = [i for i, q in enumerate(segs0) if q['L'] * st <= 3 * 1440]; m0 = int(np.random.default_rng(71000 + d).permutation(c)[0]); sg = [dict(q, a=i == m0) for i, q in enumerate(segs0)]; pb = Problem(sg, T, N, h0, hy); L = [q['L'] * st / 60 for q in sg if not q['a']]
    def put(m, z, sec, **k): e = err(sg, z); out.write(json.dumps(dict(d=d, m=m, sec=round(sec), err=np.round(e, 1).tolist(), L=L, **k)) + '\n'); out.flush(); print(d, m, 'within one step (30 min) %.3f, 1 h %.3f, 3 h %.3f, 24 h %.3f' % tuple(np.mean(e <= t) for t in (1.5 * st, 60, 180, 1440)), round(sec), 's', k, flush=True)
    for m, f in {'back to back': lambda: np.array([q['back'] for q in sg]), 'order only': lambda: B_.chain_scores(pb, [np.zeros(T) for _ in sg], True), 'greedy+': lambda: B_.greedy(sg, T, N, per, True, **G['greedy+']), 'mst+': lambda: B_.mst(sg, T, N, *PR, True), 'greedy': lambda: B_.greedy(sg, T, N, per, False, **G['greedy'])}.items():
        if (d, m) in done: continue
        t = time.time()
        if m == 'mst+' and PR is None: PR = B_.pairs(segs0, per, **G['mst+'])
        put(m, np.asarray(f(), float), time.time() - t)
    if (d, 'Time-SLAM') not in done:
        t = time.time(); x = core.timeslam(pb, H=(0, 3, 2), free_max=10 ** 5); s = x['all_starts']; fr = [i for i, q in enumerate(sg) if not q['a']]; ag = float(np.mean(np.abs(s[0] - s[1])[fr] <= 3 * per // 24)); put('Time-SLAM', x['starts'], time.time() - t, agree=round(ag, 3), ev=[round(float(e)) for e in x['evidences']], accs=[round(float(np.mean(err(sg, z) <= 60)), 3) for z in s], anchor_h=[q['L'] * st / 60 for q in sg if q['a']])
        np.savez_compressed(f'results_ts/real3/s{pad}_{d}.npz', est=x['starts'], s=[q['s'] for q in sg], back=[q['back'] for q in sg], L=[q['L'] for q in sg], node=[q['n'] for q in sg], anc=[q['a'] for q in sg], conf=x['conf'], field=x['field'].astype('f4'), T=T, Y=np.concatenate([q['y'][:, 0] * hy['sd'][0] + hy['mu'][0] for q in sg]).astype('f4'))
print('ALL DONE', flush=True)
