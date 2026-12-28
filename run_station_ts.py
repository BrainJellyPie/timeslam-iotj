"""Time-SLAM without the station on the networks from which the station was taken (Novi Sad, Beijing), limits uncertain by seven days, one anchor: the same nodes, periods and anchors as in run_station.py."""
import sys, time, os
from exp3 import *; import exp
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/stationts_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'pad')); out = open(fn, 'a')
for r, n in [j for i, j in enumerate((r, n) for r in range(8) for n in ('Novi Sad', 'Beijing AQ')) if i % nparts == part]:
    if tuple(json.dumps(x) for x in (n, r, 7)) in done: continue
    segs0, T0, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; o = 7 * per; j = int(np.random.default_rng(300 + r).permutation(N)[0])
    S = anchors([dict(q, n=q['n'] - (q['n'] > j), t=q['t'] + o) for q in segs0 if q['n'] != j], seed_of(n, r), 1); t = time.time(); y = timeslam(Problem(S, T0 + 2 * o, N - 1, h0, hy))
    d = dict(net=n, rep=r, pad=7, m='Time-SLAM', anchor=int([i for i, q in enumerate(S) if q['a']][0]), sec=round(time.time() - t, 1), **metrics(S, y['starts'], per)); out.write(json.dumps(d) + '\n'); out.flush(); print(d, flush=True)
print('ALL DONE', flush=True)
