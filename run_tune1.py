"""Settings of the two strongest comparison methods chosen again for one anchor (development cases), and their effect on the test cases with one anchor."""
import sys, json, time, os, numpy as np
from exp import *; import baselines as B_; from devcases import devcase, devanchors, CASES
import devcases
G0 = json.load(open('results_ts/tuned.json')); out = open('results_ts/tune1.jsonl', 'w'); GR = [dict(mino_h=float(m), neff=float(e)) for m in (1, 3, 6, 12, 24) for e in (1, 2, 4)]; S = {}


def place(m, segs, segs0, T, N, per, g): return B_.greedy(segs, T, N, per, True, **g) if m == 'greedy+' else B_.mst(segs, T, N, *B_.pairs(segs0, per, **g), True)


for c in range(8):
    segs0, T, N, h0, hy, Z, P = devcase(c); K = len(segs0)
    for d in range(3):
        k = np.random.default_rng(500 + CASES[c][5] + 100 * d).permutation(K)[0]; segs = [dict(q, a=i == k) for i, q in enumerate(segs0)]
        for m in ('greedy+', 'mst+'):
            for g in GR: a = metrics(segs, place(m, segs, segs0, T, N, hy['per_day'], g), hy['per_day'])['acc']; S.setdefault((m, g['mino_h'], g['neff']), []).append(a)
    print('dev', c, flush=True)
best = {}
for m in ('greedy+', 'mst+'):
    r = sorted(((np.mean(v), k) for k, v in S.items() if k[0] == m), reverse=True); best[m] = dict(mino_h=r[0][1][1], neff=r[0][1][2]); print(m, [(round(100 * a, 1), k[1:]) for a, k in r[:4]], 'setting used before', G0[m], round(100 * np.mean(S[m, G0[m]['mino_h'], G0[m]['neff']]), 1), flush=True)
for r in range(8):
    for n in ORDER:
        segs0, T, N, h0, hy, Z, P = case(n, r); segs = anchors(segs0, 100 * ORDER.index(n) + r, 1)
        for m in ('greedy+', 'mst+'): out.write(json.dumps(dict(net=n, rep=r, a=1, m=m, g=best[m], **metrics(segs, place(m, segs, segs0, T, N, hy['per_day'], best[m]), hy['per_day']))) + '\n'); out.flush()
R = [json.loads(l) for l in open('results_ts/tune1.jsonl')]
for m in ('greedy+', 'mst+'): print('test, one anchor', m, round(100 * np.mean([d['acc'] for d in R if d['m'] == m]), 1))
print('ALL DONE')
