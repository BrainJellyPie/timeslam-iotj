"""Wider grids where the best development setting lay at the edge of the first grid."""
import sys, json, time
from devcases import *; import baselines as B
out = open('results_ts/tune_2.jsonl', 'w')
for c in range(len(CASES)):
    segs0, T, N, h0, hy, Z, P = devcase(c); per = hy['per_day']
    for a in (.02, .10):
        segs = devanchors(segs0, c, a); pb = Problem(segs, T, N, h0, hy); J = [(f + '+', dict(temp=t), lambda f=f, t=t: getattr(B, f)(pb, True, temp=t)) for f in ('ncc', 'dtw', 'clim') for t in (10., 30., 100.)]
        for mh in (3., 4., 5.):
            for ne in (2., 4.):
                g = dict(mino_h=mh, neff=ne); pr = B.pairs(segs0, per, **g)
                for o in (False, True): J += [('greedy' + '+' * o, g, lambda g=g, o=o: B.greedy(segs, T, N, per, o, **g)), ('mst' + '+' * o, g, lambda pr=pr, o=o: B.mst(segs, T, N, *pr, o))]
        for m, g, f in J: t = time.time(); x = f(); out.write(json.dumps(dict(case=c, net=CASES[c][0], a=a, m=m, g=g, sec=round(time.time() - t, 2), **metrics(segs, x, per))) + '\n')
    print(c, flush=True)
