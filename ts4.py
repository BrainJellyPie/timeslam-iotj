"""Time-SLAM, complete search over candidate maps. Two maps are grown first, outward from the anchors and over the whole period at once. If they agree, the better one is kept.
If they differ, or if fewer than two starts are known, further maps follow: other rules of growth, maps whose placements are final while they grow, and maps that ignore the anchors. Every map is refined by joint rounds before the comparison."""
import numpy as np
from core import *
from seq2 import solve_fix, HF
FIN = dict(beta0=1., grow=1., iters=6, raw=True, keep_post=False)


def anchor_profile(pb, st, reach=48):
    """Sum of the scores of the anchors against the map of all other segments, when the anchors start up to `reach` hours earlier or later than they do."""
    segs, T, N, C, hy = pb.segs, pb.T, pb.N, pb.C, pb.hy; per = hy['per_day']; phi = hy['phi']; anc = [i for i, q in enumerate(segs) if q['a']]; z = lambda *s: np.zeros(s); hn = z(N, T, C); whit = lambda x: np.vstack([x[:1], x[1:] - phi * x[:-1]]); st = np.clip(np.asarray(st, int), 0, np.array([T - q['L'] for q in segs]))
    mu, P, V = pb.field(z(T, C, C), z(T, C), z(T, C, C), z(T, C)); vw = [pb.view(mu, P, V, hn[n]) for n in range(N)]
    for it in range(5):
        J, h, JL, hL = z(T, C, C), z(T, C), z(T, C, C), z(T, C); wh = [f64(pb.mt + whit(hn[n])) for n in range(N)]
        for i, q in enumerate(segs):
            if not q['a']: pb.add(i, int(st[i]), 1., vw[q['n']], hn[q['n']], wh[q['n']], J, h, JL, hL)
        mu, P, V = pb.field(J, h, JL, hL)
        for n in range(N):
            I = [i for i in pb.by[n] if not segs[i]['a']]
            for c in range(C if I else 0):
                t = np.concatenate([np.arange(st[i], st[i] + segs[i]['L']) for i in I]); y = np.concatenate([segs[i]['y'][:, c] for i in I]); r = y - pb.m[t, c] - mu[t, c]; ok = np.isfinite(r); H = pb.H[t][ok]; hn[n, :, c] = pb.H @ np.linalg.solve(H.T @ H + np.diag(1. / np.r_[hy['vb'][c], [hy['vh'][c]] * 4]) * hy['Se'][c], H.T @ r[ok])
            vw[n] = pb.view(mu, P, V, hn[n])
    D = np.arange(-reach * per // 24, reach * per // 24 + 1); o = np.zeros(len(D))
    for i in anc: sc = pb.score(i, vw[segs[i]['n']]); g = segs[i]['t'] + D; o += np.where((g >= 0) & (g <= T - segs[i]['L']), sc[np.clip(g, 0, T - 1)], -1e6)
    return D, o - o[len(D) // 2]


def to_calendar(pb, r, least_h=2., gain=10., **kf):
    """The anchors decide the position of the map on the calendar: when they prefer another common start of all segments clearly, the map moves."""
    segs, per = pb.segs, pb.hy['per_day']; cap = np.array([pb.T - q['L'] for q in segs]); moved = 0
    for _ in range(2):
        D, o = anchor_profile(pb, r['starts']); b = int(o.argmax())
        if abs(D[b]) < least_h * per / 24 or o[b] < gain: break
        r = solve(pb, init=np.clip(r['starts'] - D[b], 0, cap), **kf); moved -= int(D[b])
    return r, moved


def timeslam4(pb, H=(0, 3, 1, 2, 4, 5, 6), C=(0, 3), HFREE=(0, 5, 3), CFREE=(0, 3), temper=None, full=False, grow_final=.02, **kw):
    segs, per = pb.segs, pb.hy['per_day']; anc = [i for i, q in enumerate(segs) if q['a']]; na = len(anc); free = [i for i, q in enumerate(segs) if not q['a']]; R, tag = [], []; tol = 3 * per // 24; cap = np.array([pb.T - q['L'] for q in segs])
    if na == 0: H = tuple(h for h in H if h != 2)
    for h in H[:2]: R.append(solve(pb, seed=h, keep_post=False, raw=True, **{**HYP[h], **kw})); tag.append(f'r{h}')
    agree = float(np.mean(np.abs(R[0]['starts'] - R[1]['starts'])[free] <= tol)); kf = {**kw, **FIN}
    if agree < .95 or na < 2 or full:
        for h in H[2:]: R.append(solve(pb, seed=h, keep_post=False, raw=True, **{**HYP[h], **kw})); tag.append(f'r{h}')
        for h in C: R.append(solve(pb, init=solve_fix(pb, grow=grow_final, keep_post=False, **HF[h], **kw)['starts'], **kf)); tag.append(f'c{h}')
        if na:
            p0 = Problem([dict(q, a=False) for q in segs], pb.T, pb.N, pb.h0, pb.hy)
            for kind, hs in (('r', HFREE), ('c', CFREE)):
                for h in hs: s = (solve(p0, seed=50 + h, keep_post=False, **{**HYP[h], **kw}) if kind == 'r' else solve_fix(p0, grow=grow_final, keep_post=False, **HF[h], **kw))['starts']; d = int(np.median([segs[i]['t'] - s[i] for i in anc])); R.append(solve(pb, init=np.clip(s + d, 0, cap), **kf)); tag.append(f'f{kind}{h}')
    if na == 0:
        s0 = R[int(np.argmax([r['evidence'] for r in R]))]['starts']
        for d in (-per, per): R.append(solve(pb, init=np.clip(s0 + d, 0, cap), **kf)); tag.append('shift')
    b = int(np.argmax([r['evidence'] for r in R])); r = R[b]; moved = 0
    if na: r, moved = to_calendar(pb, r, **kf)
    r['moved'] = moved; r['evidences'] = [float(x['evidence']) for x in R]; r['all_starts'] = [x['starts'] for x in R]; r['pick'] = b; r['tags'] = tag; r['agree'] = agree
    if temper: r['starts'], r['conf'], r['post'] = retemper(pb, r, temper)
    return r
