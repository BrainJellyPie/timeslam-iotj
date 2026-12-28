"""Sequential matching followed by repeated replacement: every segment is taken out, compared with the mean of all others by the same correlation score, and put back at its best start between its neighbors, until nothing changes."""
import ctypes, numpy as np
import baselines as B
from baselines import *


def iterate(segs, T, N, per, st, order=True, neff=1., mino_h=3., rounds=20):
    K = len(segs); st = np.array(st, int); mino = int(round(mino_h * per / 24)); nf = neff * per / 24; by = [[i for i in range(K) if segs[i]['n'] == n] for n in range(N)]; D = segs[0]['y'].shape[1]; F = [f32(q['y']) for q in segs]; nm = [np.nanmean(np.concatenate([segs[i]['y'] for i in I]), 0) if I else 0 for I in by]; A = np.zeros((T, D)); W = np.zeros((T, D)); V = []
    for i, q in enumerate(segs): v = q['y'] - nm[q['n']]; ok = np.isfinite(v); V.append((np.where(ok, v, 0), ok)); A[st[i]:st[i] + q['L']] += V[i][0]; W[st[i]:st[i] + q['L']] += ok
    for it in range(rounds):
        ch = 0
        for i in np.random.default_rng(it).permutation(K):
            if segs[i]['a']: continue
            L = int(segs[i]['L']); s0 = st[i]; A[s0:s0 + L] -= V[i][0]; W[s0:s0 + L] -= V[i][1]; lo, hi = 0, T - L
            if order:
                I = by[segs[i]['n']]; p = I.index(i); lo = st[I[p - 1]] + segs[I[p - 1]]['L'] if p else 0; hi = (st[I[p + 1]] if p + 1 < len(I) else T) - L
            if hi >= lo:
                M = f32((A / np.maximum(W, 1)).T); m = u8((W > .5).all(1)); S = np.full(T, -9., np.float32); B.B_.ncc_ref(D, L, B._p(F[i]), T, B._p(M), B._p(m), int(lo), int(hi) + 1, mino, ctypes.c_float(nf), B._p(S)); k = int(S[lo:hi + 1].argmax())
                if S[lo + k] > -9 and lo + k != s0: st[i] = lo + k; ch += 1
            A[st[i]:st[i] + L] += V[i][0]; W[st[i]:st[i] + L] += V[i][1]
        if ch == 0: break
    return st, it + 1
