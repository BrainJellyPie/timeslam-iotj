"""Third grid, again on the development cases: the best settings of the placement and synchronisation methods lay at the edge of the first two grids."""
import sys, json, time
from devcases import *; import baselines as B
part = int(sys.argv[1]); out = open(f'results_ts/tune_3_{part}.jsonl', 'w')
for c in range(part, len(CASES), 2):
    segs0, T, N, h0, hy, Z, P = devcase(c); per = hy['per_day']
    PR = {(mh, ne): B.pairs(segs0, per, mino_h=mh, neff=ne) for mh, ne in ((1., 2.), (1., 4.), (2., 2.), (2., 4.), (3., 1.), (3., 8.), (12., 1.), (36., 4.), (24., 8.))}
    for a in (.02, .10):
        segs = devanchors(segs0, c, a); J = []
        for (mh, ne), pr in PR.items():
            g = dict(mino_h=mh, neff=ne)
            for o in (False, True): J += [('greedy' + '+' * o, g, lambda g=g, o=o: B.greedy(segs, T, N, per, o, **g)), ('mst' + '+' * o, g, lambda pr=pr, o=o: B.mst(segs, T, N, *pr, o))]
            if mh >= 24:
                for q in (.97, .99):
                    for kn in (1, 2): J += [(f, dict(q=q, kn=kn, **g), lambda f=f, pr=pr, q=q, kn=kn: getattr(B, f)(segs, T, *pr, per, q=q, kn=kn)) for f in ('transync', 'cemp')]
        for m, g, f in J: t = time.time(); x = f(); out.write(json.dumps(dict(case=c, net=CASES[c][0], a=a, m=m, g=g, sec=round(time.time() - t, 2), **metrics(segs, x, per))) + '\n')
    out.flush(); print(c, flush=True)
