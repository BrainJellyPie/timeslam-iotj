"""One of the anchors carries a wrong time, by 1 h or by 24 h. 2 % and 5 % anchors, all networks, first two test periods."""
import sys, time, os
from exp3 import *
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/wrong_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'a', 'x')); out = open(fn, 'a')
for a, x, r, n in [j for i, j in enumerate((a, x, r, n) for a in (.02, .05) for x in (0, 1, 24) for r in range(2) for n in ORDER) if i % nparts == part]:
    if tuple(json.dumps(q) for q in (n, r, a, x)) in done: continue
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; segs = anchors(segs0, seed_of(n, r), a); I = [i for i, q in enumerate(segs) if q['a']]; w = int(np.random.default_rng(4000 + r).permutation(I)[0]); sh = x * per // 24; true = [dict(q) for q in segs]
    if sh: t1 = segs[w]['t'] + (sh if segs[w]['t'] + sh + segs[w]['L'] <= T else -sh); segs = [dict(q, t=t1) if i == w else q for i, q in enumerate(segs)]
    room = True
    for nn in {q['n'] for q in segs}:
        J = [q for q in segs if q['n'] == nn]; e = 0
        for q in J:
            if q['a']: room &= q['t'] >= e and q['t'] >= 0; e = q['t'] + q['L']
            else: e += q['L']
        room &= e <= T
    t = time.time(); y = timeslam(Problem(segs, T, N, h0, hy)); d = dict(net=n, rep=r, a=a, x=x, room=bool(room), agree=y['agree'], sec=round(time.time() - t, 1), **metrics(true, y['starts'], per)); out.write(json.dumps(d) + '\n'); out.flush(); print(a, x, n, r, round(d['acc'], 3), d['sec'], flush=True)
print('ALL DONE', flush=True)
