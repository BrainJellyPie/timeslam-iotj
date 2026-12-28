"""Pairwise offsets solved jointly with the order of the segments: truncated least squares over the starts of all segments, where the gaps between the segments of
a node cannot be negative and all segments lie inside the period. dev: choice of the pairs. test: 2 % anchors and one anchor."""
import sys, json, time, os, numpy as np
from scipy.optimize import nnls
from exp import *; import baselines as B_; from devcases import devcase, devanchors


def ordered_sync(segs, T, N, Sc, Of, per, q=.99, kn=1, shrink=.85):
    """Unknowns are the gaps (all nonnegative), one more than the segments of a node, so that order and period hold by construction."""
    I, J, o, s = B_.edges(Sc, Of, q=q, kn=kn); K = len(segs); by = [[i for i in range(K) if segs[i]['n'] == n] for n in range(N)]; off = np.zeros(K); G = np.zeros((K, K + N)); c = 0; rows, rhs = [], []; w0 = float(np.median(s))
    for n in range(N):
        a = 0.; m = len(by[n]); tot = sum(segs[i]['L'] for i in by[n])
        for z, i in enumerate(by[n]): G[i, c:c + z + 1] = 1; off[i] = a; a += segs[i]['L']
        r = np.zeros(K + N); r[c:c + m + 1] = 1; rows.append(1e2 * w0 * r); rhs.append(1e2 * w0 * (T - tot)); share = (T - tot) / (m + 1)
        for z in range(m + 1): r = np.zeros(K + N); r[c + z] = 1e-2 * w0; rows.append(r); rhs.append(1e-2 * w0 * share)                                     # weak pull to equal gaps for segments without a partner
        c += m + 1
    for i, u in enumerate(segs):
        if u['a']: rows.append(1e2 * w0 * G[i]); rhs.append(1e2 * w0 * (u['t'] - off[i]))
    A0, b0 = np.array(rows), np.array(rhs); keep = np.ones(len(I), bool); eps = float(T); x = None
    for it in range(45):
        A = np.vstack([A0, s[keep, None] * (G[J[keep]] - G[I[keep]])]); b = np.r_[b0, s[keep] * (o[keep] - off[J[keep]] + off[I[keep]])]; g = nnls(A.T @ A + 1e-9 * np.eye(K + N), A.T @ b, maxiter=20 * (K + N))[0]; x = G @ g + off; r = np.abs(x[J] - x[I] - o); eps = max(eps * shrink, 1.5 * per / 24); k2 = r <= max(eps, np.quantile(r, .02))
        if eps <= 1.5 * per / 24 and (k2 == keep).all(): break
        keep = k2
    x = np.clip(np.round(x), 0, [T - u['L'] for u in segs]).astype(int); return np.array([u['t'] if u['a'] else x[i] for i, u in enumerate(segs)])


if __name__ == '__main__':
    part, nparts, what = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; fn = f'results_ts/sync_{what}_{part}.jsonl'; done = {json.dumps([json.loads(l)[k] for k in ('net', 'rep', 'a', 'p', 'q')]) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a'); PS = [(12, 1), (24, 4), (8, 4)]; QS = [(.97, 1), (.99, 1), (.99, 3), (.997, 3)]
    if what == 'dev': jobs = [('dev', c, a, p, q) for c in range(8) for a in (.02, .10) for p in PS for q in QS]
    else: p, q = json.loads(sys.argv[4]); jobs = [(n, r, a, tuple(p), tuple(q)) for r in range(8) for n in ORDER for a in (.02, 1, .01, .05, .10)]
    C = {}
    for n, r, a, p, q in jobs:
        if (r if n == 'dev' else r * 5 + ORDER.index(n)) % nparts != part or json.dumps([n, r, a, p, q]) in done: continue
        if (n, r) not in C: C.clear(); C[n, r] = devcase(r) if n == 'dev' else case(n, r)
        segs0, T, N, h0, hy, Z, P = C[n, r]; per = hy['per_day']; segs = devanchors(segs0, r, a) if n == 'dev' else anchors(segs0, 100 * ORDER.index(n) + r, a)
        if ('p', p) not in C: C['p', p] = B_.pairs(segs0, per, mino_h=p[0], neff=p[1])
        t = time.time(); x = ordered_sync(segs, T, N, *C['p', p], per, q=q[0], kn=q[1]); d = dict(net=n, rep=r, a=a, p=p, q=q, sec=round(time.time() - t, 1), **metrics(segs, x, per)); out.write(json.dumps(d) + '\n'); out.flush(); print(n, r, a, p, q, round(d['acc'], 3), d['sec'], flush=True)
    print('ALL DONE', flush=True)
