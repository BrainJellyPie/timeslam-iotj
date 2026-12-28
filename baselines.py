"""Comparison methods. Every method receives the same segments, anchors and commissioning record as Time-SLAM.

greedy     data-driven synchronisation (Lukac et al., IPSN 2009): segments are correlated with the running mean of what is already placed, best match first
ncc, dtw   every segment alone against the anchored reference (normalised correlation; subsequence DTW)
clim       every segment alone against the daily and seasonal pattern (the principle of Sundial, applied to the available variables)
mst, transync, cemp, gnnsync   offsets of all segment pairs followed by a global synchronisation; cemp and gnnsync end with the same local refinement
greedy on learned embeddings   the same greedy placement on TS2Vec, SoftCLT, Mantis or a supervised cross-node encoder
order=True adds the boot order: a start must lie between the placed neighbours of the same node.
"""
import os, ctypes, numpy as np
from core import *
from core import K_, _p
B_ = ctypes.CDLL(os.path.join(_d if '_d' in globals() else os.path.dirname(os.path.abspath(__file__)), 'base.so'))
u8 = lambda a: np.ascontiguousarray(a, np.uint8)


def feasible(segs, by, i, placed, st, T):
    """Interval of starts allowed by the already placed segments of the same node."""
    n = segs[i]['n']; I = by[n]; k = I.index(i); lo, hi = 0, T - segs[i]['L']; acc = 0
    for q in reversed(I[:k]):
        if placed[q]: lo = max(lo, st[q] + segs[q]['L'] + acc); break
        acc += segs[q]['L']
    else: lo = max(lo, acc)
    acc = 0
    for q in I[k + 1:]:
        if placed[q]: hi = min(hi, st[q] - segs[i]['L'] - acc); break
        acc += segs[q]['L']
    else: hi = min(hi, T - segs[i]['L'] - acc)
    return int(lo), int(hi)


def centre_(segs): return [q['y'] - np.nanmean(q['y'], 0, keepdims=True) if np.isfinite(q['y']).any() else q['y'] for q in segs]


def centred(segs, emb, how):
    """Embeddings without the mean of their node or of their own boot, as unit vectors."""
    E = [np.asarray(e, float) for e in emb]
    if how == 'node': m = {n: np.concatenate([e for e, q in zip(E, segs) if q['n'] == n]).mean(0) for n in {q['n'] for q in segs}}; E = [e - m[q['n']] for e, q in zip(E, segs)]
    if how == 'boot': E = [e - e.mean(0) for e in E]
    return [e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6) for e in E]


def greedy(segs, T, N, per, order=False, emb=None, neff=3., mino_h=8., centre=None):
    K = len(segs); mino = int(round(mino_h * per / 24)); by = [[i for i in range(K) if segs[i]['n'] == n] for n in range(N)]; st = np.full(K, -1); placed = np.zeros(K, bool); nf = neff * per / 24
    if emb is None:
        F = [f32(q['y']) for q in segs]; D = F[0].shape[1]; S = np.full((K, T), -9., np.float32); A = np.zeros((T, D)); W = np.zeros((T, D)); node_mean = [np.nanmean(np.concatenate([segs[i]['y'] for i in I]), 0) if I else 0 for I in by]
    else: F = [f32(z) for z in (centred(segs, emb, centre) if centre else emb)]; D = F[0].shape[1]; S = np.zeros((K, T), np.float32); Nn = np.zeros((K, T), np.float32); R = np.zeros((T, D), np.float32); W = np.zeros((T, 1))
    def put(i, s):
        s = int(s); L = int(segs[i]['L']); st[i] = s; placed[i] = True
        if emb is None:
            v = segs[i]['y'] - node_mean[segs[i]['n']]; ok = np.isfinite(v); A[s:s + L] += np.where(ok, v, 0); W[s:s + L] += ok; M = f32((A / np.maximum(W, 1)).T); m = u8((W > 0).all(1))
        else: R[s:s + L] += F[i]; W[s:s + L] += 1; m = u8(W[:, 0] > 0); Rm = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-6); Rm = f32(Rm)      # mean direction, so that hours with many boots do not attract more
        for j in np.where(~placed)[0]:
            Lj = int(segs[j]['L']); a, b = max(0, s - Lj + 1), min(T - Lj + 1, s + L)
            if b <= a: continue
            if emb is None: B_.ncc_ref(D, Lj, _p(F[j]), T, _p(M), _p(m), a, b, mino, ctypes.c_float(nf), _p(S[j]))
            else: B_.dot_ref(D, Lj, _p(F[j]), T, _p(Rm), _p(m), a, b, _p(S[j]), _p(Nn[j]))
    for i in range(K):
        if segs[i]['a']: put(i, segs[i]['t'])
    if not placed.any(): i = int(np.argmax([q['L'] for q in segs])); put(i, (T - segs[i]['L']) // 2)
    for _ in range(K - int(placed.sum())):
        best = (-1e9, -1, -1)
        for i in np.where(~placed)[0]:
            lo, hi = feasible(segs, by, i, placed, st, T) if order else (0, T - segs[i]['L'])
            if hi < lo: lo = hi = int(np.clip((lo + hi) // 2, 0, T - segs[i]['L']))
            if emb is None: v = S[i, lo:hi + 1]
            else: n = Nn[i, lo:hi + 1]; v = np.where(n >= min(mino, segs[i]['L']), S[i, lo:hi + 1] / np.maximum(n, 1) * np.sqrt(np.minimum(n, 4 * per) / per), -9)
            s = int(v.argmax())
            if v[s] > best[0]: best = (v[s], i, lo + s)
        if best[1] < 0 or best[0] <= -9:
            i = int(np.where(~placed)[0][0]); lo, hi = feasible(segs, by, i, placed, st, T) if order else (0, T - segs[i]['L']); best = (0, i, int(np.clip((lo + hi) // 2, 0, T - segs[i]['L'])))
        put(best[1], best[2])
    return st


def chain_scores(pb, S, order, temp=1.):
    """Place segments from a score volume: best start alone, or with the semi-Markov order model of Time-SLAM."""
    st = np.array([q['t'] if q['a'] else -1 for q in pb.segs]); lw, lr = gap_law(pb.hy['per_day'], GAP_W)
    for n in range(pb.N):
        I = pb.by[n]
        if not I: continue
        sc = np.full((len(I), pb.T), -1e18)
        for a, i in enumerate(I):
            if pb.segs[i]['a']: sc[a, pb.segs[i]['t']] = 0
            else: E = pb.T - pb.segs[i]['L'] + 1; sc[a, :E] = S[i][:E] * temp
        po = pb.chain(sc, I, lw, lr)[0] if order else sc
        for a, i in enumerate(I):
            if not pb.segs[i]['a']: st[i] = int(po[a].argmax())
    return st


def reference(pb):
    """Anchored readings averaged at every step; the climatology fills nothing in, unknown steps stay unknown."""
    A = np.zeros((pb.T, pb.C)); W = np.zeros((pb.T, pb.C))
    for q in pb.segs:
        if q['a']: ok = np.isfinite(q['y']); A[q['t']:q['t'] + q['L']] += np.where(ok, q['y'], 0); W[q['t']:q['t'] + q['L']] += ok
    return f32((A / np.maximum(W, 1)).T), u8((W > 0).all(1))


def ncc(pb, order=False, temp=1.):
    M, m = reference(pb); per = pb.hy['per_day']; S = np.full((pb.K, pb.T), -9., np.float32); base = f32(pb.m.T); M = np.where(m[None] > 0, M, base).astype(np.float32); one = u8(np.ones(pb.T)); cs = np.cumsum(np.r_[0, m])
    for i, q in enumerate(pb.segs):
        if q['a']: continue
        E = pb.T - q['L'] + 1; B_.ncc_ref(pb.C, q['L'], _p(f32(q['y'])), pb.T, _p(f32(M)), _p(one), 0, E, 4, ctypes.c_float(3 * per / 24), _p(S[i])); S[i, :E] *= np.sqrt((cs[q['L']:] - cs[:-q['L']]) / q['L'] + .05)[:E]
    return chain_scores(pb, S, order, temp)


def dtw(pb, order=False, temp=1.):
    M, m = reference(pb); per = pb.hy['per_day']; S = np.full((pb.K, pb.T), -1e9, np.float32); v = np.nanmean([np.nanvar(q['y'], 0).mean() for q in pb.segs])
    for i, q in enumerate(pb.segs):
        if not q['a']: B_.dtw_ref(pb.C, q['L'], _p(f32(q['y'])), pb.T, _p(M), _p(m), max(1, per // 12), ctypes.c_float(2 * v), _p(S[i]))
    return chain_scores(pb, S, order, temp / (2 * float(np.mean(pb.hy['Se'])) + .1))


def clim(pb, order=False, temp=1.):
    z = np.zeros; vw = pb.view(*pb.field(z((pb.T, pb.C, pb.C)), z((pb.T, pb.C)), z((pb.T, pb.C, pb.C)), z((pb.T, pb.C))), z((pb.T, pb.C)))
    return chain_scores(pb, [None if q['a'] else pb.score(i, vw) for i, q in enumerate(pb.segs)], order, temp)


def pairs(segs, per, mino_h=8., neff=3.):
    K = len(segs); C = segs[0]['y'].shape[1]; Ls = i32([q['L'] for q in segs]); st = i32(np.r_[0, np.cumsum(Ls)[:-1]]); X = f32(np.concatenate([q['y'] for q in segs])); Sc = np.zeros((K, K), np.float32); Of = np.zeros((K, K), np.int32)
    B_.allpairs(K, C, _p(st), _p(Ls), _p(i32([q['n'] for q in segs])), _p(X), int(mino_h * per / 24), ctypes.c_float(neff * per / 24), _p(Sc), _p(Of)); return Sc, Of


def mst(segs, T, N, Sc, Of, order=False):
    K = len(segs); by = [[i for i in range(K) if segs[i]['n'] == n] for n in range(N)]; st = np.full(K, -1); inn = np.zeros(K, bool)
    for i, q in enumerate(segs):
        if q['a']: st[i] = q['t']; inn[i] = True
    S = np.where(np.eye(K, dtype=bool), -1e9, Sc).astype(float); L = np.array([q['L'] for q in segs])
    while not inn.all():
        P, F = np.where(inn)[0], np.where(~inn)[0]; pos = st[P][:, None] + Of[np.ix_(P, F)]; V = S[np.ix_(P, F)].copy(); lo, hi = np.zeros(len(F), int), T - L[F]
        if order: lo, hi = np.array([feasible(segs, by, j, inn, st, T) for j in F]).T
        else: lo, hi = lo - L[F], hi + L[F]
        V[(pos < lo) | (pos > hi)] = -1e8; a, b = np.unravel_index(V.argmax(), V.shape); j = F[b]; st[j] = pos[a, b] if V[a, b] > -1e7 else int(np.clip((lo[b] + hi[b]) // 2, 0, T - L[j])); st[j] = np.clip(st[j], 0, T - L[j]); inn[j] = True
    return st


def ls_sync(K, I, J, o, w, anc, t0, x0=None):
    """Weighted least squares for x_J - x_I = o with the anchors fixed. A node without any edge stays at x0."""
    w = w / w.max(); A = np.zeros((K, K)); b = np.zeros(K); np.add.at(A, (I, I), w); np.add.at(A, (J, J), w); np.add.at(A, (I, J), -w); np.add.at(A, (J, I), -w); np.add.at(b, J, w * o); np.add.at(b, I, -w * o); f = np.setdiff1d(np.arange(K), anc); x = np.zeros(K) if x0 is None else x0.astype(float).copy(); x[anc] = t0; r = 1e-9
    x[f] = np.linalg.solve(A[np.ix_(f, f)] + r * np.eye(len(f)), b[f] - A[np.ix_(f, anc)] @ t0 + r * x[f]); return x


def edges(Sc, Of, q=.99, kn=6):
    """The strongest share 1 - q of all pairs and the kn best partners of every segment."""
    K = len(Sc); U = np.triu(Sc, 1); th = np.quantile(Sc[Sc > 0], q); near = np.zeros_like(U, bool); top = np.argsort(-Sc, 1)[:, :kn]; near[np.arange(K)[:, None], top] = True; m = (np.triu(np.ones((K, K)), 1) > 0) & (Sc > 0) & ((U > th) | near | near.T); I, J = np.where(m); return I, J, Of[I, J].astype(float), Sc[I, J].astype(float)


def anchors_of(segs): a = np.array([i for i, q in enumerate(segs) if q['a']]); return a, np.array([segs[i]['t'] for i in a], float)


def refine(x, I, J, o, w, anc, t0, per, start_h=48.):
    """Truncated least squares started from a solution: offsets that disagree by more than a shrinking threshold are left out."""
    eps = start_h * per / 24
    for _ in range(25):
        k = np.abs(x[J] - x[I] - o) <= eps
        if k.sum() < 2: break
        x = ls_sync(len(x), I[k], J[k], o[k], w[k], anc, t0, x); eps = max(eps * .8, 1.5 * per / 24)
    return x


def transync(segs, T, Sc, Of, per, **kw):
    """Truncated least squares (Huang et al., NeurIPS 2017)."""
    I, J, o, s = edges(Sc, Of, **kw); K = len(segs); anc, t0 = anchors_of(segs); keep = np.ones(len(I), bool); eps = float(T); x = None
    for it in range(60):
        x = ls_sync(K, I[keep], J[keep], o[keep], s[keep], anc, t0, x); r = np.abs(x[J] - x[I] - o); eps = max(eps * .85, 1.5 * per / 24); keep = r <= max(eps, np.quantile(r, .02))
    return np.clip(x.round(), 0, [T - q['L'] for q in segs]).astype(int)


def cemp(segs, T, Sc, Of, per, iters=12, polish=True, **kw):
    """Cycle-edge message passing (Lerman and Shi, 2022): edges are weighted by the consistency of their triangles, then weighted least squares."""
    I, J, o, s = edges(Sc, Of, **kw); K = len(segs); G = np.full((K, K), np.nan); G[I, J] = o; G[J, I] = -o; E = np.isfinite(G); G0 = np.where(E, G, 0); u = per / 24.; D = []; M = []
    for e in range(len(I)): k = E[I[e]] & E[J[e]]; D.append(np.minimum(np.abs(G0[I[e], k] + G0[k, J[e]] - o[e]) / (6 * u), 1)); M.append(np.where(k)[0])
    has = np.array([len(d) > 0 for d in D]); c = np.array([d.mean() if len(d) else 1 for d in D]); beta = 1.
    for it in range(iters):
        W = np.zeros((K, K)); w = np.exp(-beta * c); W[I, J] = w; W[J, I] = w; c = np.array([(W[I[e], M[e]] * W[M[e], J[e]]) @ D[e] / max((W[I[e], M[e]] * W[M[e], J[e]]).sum(), 1e-300) if len(D[e]) else 1. for e in range(len(I))]); beta = min(beta * 1.6, 40)
    if has.any() and (~has).any(): c[~has] = np.median(c[has])                      # an edge without a triangle says nothing about its own consistency
    anc, t0 = anchors_of(segs); w = np.maximum(np.exp(-20 * c), 1e-5) * s; x = ls_sync(K, I, J, o, w, anc, t0)
    for _ in range(15): r = np.abs(x[J] - x[I] - o); x = ls_sync(K, I, J, o, w / np.maximum(r, u), anc, t0, x)
    if polish: x = refine(x, I, J, o, w, anc, t0, per)
    return np.clip(x.round(), 0, [T - q['L'] for q in segs]).astype(int)
