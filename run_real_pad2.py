"""Real reboots with limits that are uncertain by seven days on either side. One anchor: the check of the common shift, applied to the placements of run_real2.py. Two anchors: the complete method, and sequential matching + order."""
import sys, time, os, json
from real2 import *; from ts4 import timeslam4, to_calendar; import baselines as B_
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/realpad2_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('w', 'd', 'm')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a'); G = json.load(open('results_ts/tuned.json')); kf = dict(beta0=1., grow=1., iters=6, raw=True, keep_post=False)
for w in range(6):
    if w % nparts != part: continue
    segs0, T, N, h0, hy, P, allb = problem(w, 'Lausanne', 7)
    for d in range(5):
        segs = draw(segs0, w, d); one = [i for i, q in enumerate(segs) if q['a']][0]; p = [int(i) for i in np.random.default_rng(97000 + w + 1000 * d).permutation(len(segs)) if i != one][0]; two = [dict(q, a=i in (one, p)) for i, q in enumerate(segs)]
        def put(m, sg, z, t, **k): e = err(sg, z); out.write(json.dumps(dict(w=w, d=d, m=m, acc=float(np.mean(e <= 15)), acc1=float(np.mean(e <= 60)), sec=round(time.time() - t, 1), **k)) + '\n'); out.flush(); print(w, d, m, round(float(np.mean(e <= 15)), 3), k, round(time.time() - t), flush=True)
        if (w, d, 'one anchor, check') not in done:
            t = time.time(); z = np.load(f'results_ts/real2/Lausanne_7_{w}_{d}.npz')['est'].astype(int); r, mv = to_calendar(Problem(segs, T, N, h0, hy), dict(starts=z), **kf); put('one anchor, check', segs, r['starts'], t, moved=mv)
        if (w, d, 'two, sequential') not in done: t = time.time(); put('two, sequential', two, B_.greedy(two, T, N, PER, True, **G['greedy+']), t)
        if (w, d, 'two, Time-SLAM') not in done: t = time.time(); x = timeslam4(Problem(two, T, N, h0, hy), H=(0, 3, 2), C=(), HFREE=(0, 3), CFREE=()); put('two, Time-SLAM', two, x['starts'], t, moved=x['moved'], agree=x['agree'])
print('ALL DONE', flush=True)
