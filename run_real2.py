"""Real reboot schedules, one known start per period, five draws of the known start. arguments: part, parts, source, padding in days."""
import sys, json, time, os, numpy as np
from real2 import *; import baselines as B_
part, nparts, src, pad = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]); fn = f'results_ts/real2_{src}_{pad}_{part}.jsonl'; os.makedirs('results_ts/real2', exist_ok=True); done = {tuple(json.loads(l)[k] for k in ('w', 'd', 'm')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a'); G = json.load(open('results_ts/tuned.json')); nd = int(sys.argv[5]) if len(sys.argv) > 5 else 5
for w in range(6):
    if w % nparts != part: continue
    segs0, T, N, h0, hy, P, allb = problem(w, src, pad); free = [T / 6 - sum(q['L'] for q in segs0 if q['n'] == n) / 6 for n in range(N)]; print('period', w, 'nodes', N, 'segments', len(segs0), 'of', allb, 'at least 1 h', sum(q['L'] >= 6 for q in segs0), 'median free time per node h %.1f' % np.median(free), flush=True); beta, _ = commission_temperature(P, h0, hy, seeds=(0,)); PR = {k: B_.pairs(segs0, PER, **G[k]) for k in ('mst', 'mst+')}
    for d in range(nd):
        segs = draw(segs0, w, d); L = [q['L'] for q in segs if not q['a']]; pb = Problem(segs, T, N, h0, hy)
        def put(m, z, sec, **k): out.write(json.dumps(dict(w=w, d=d, m=m, sec=round(sec, 1), beta=beta, L=L, err=np.round(err(segs, z), 2).tolist(), **k)) + '\n'); out.flush()
        if (w, d, 'Time-SLAM') not in done:
            t = time.time(); x = timeslam(pb, H=(0, 3, 2), temper=beta); s = x['all_starts']; ag = float(np.mean(np.abs(s[0] - s[1])[[i for i, q in enumerate(segs) if not q['a']]] <= 18)); put('Time-SLAM', x['starts'], time.time() - t, agree=ag); np.savez_compressed(f'results_ts/real2/{src}_{pad}_{w}_{d}.npz', est=x['starts'], s=[q['s'] for q in segs], back=[q['back'] for q in segs], L=[q['L'] for q in segs], node=[q['n'] for q in segs], anc=[q['a'] for q in segs], conf=x['conf'], field=x['field'].astype('f4'), mu=hy['mu'], sd=hy['sd'], T=T); print(w, d, 'Time-SLAM within 10 min %.3f' % np.mean(err(segs, x['starts']) <= 10), 'agree %.2f' % ag, round(time.time() - t), 's', flush=True)
        for m, f in {'greedy+': lambda: B_.greedy(segs, T, N, PER, True, **G['greedy+']), 'greedy': lambda: B_.greedy(segs, T, N, PER, False, **G['greedy']), 'mst+': lambda: B_.mst(segs, T, N, *PR['mst+'], True), 'mst': lambda: B_.mst(segs, T, N, *PR['mst'], False), 'order only': lambda: B_.chain_scores(pb, [np.zeros(T) for _ in segs], True), 'back to back': lambda: np.array([q['back'] for q in segs])}.items():
            if (w, d, m) in done: continue
            t = time.time(); z = np.asarray(f()); put(m, z, time.time() - t); print(w, d, m, '%.3f' % np.mean(err(segs, z) <= 10), flush=True)
print('ALL DONE', flush=True)
