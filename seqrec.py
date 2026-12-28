"""Sequential matching with everything that the commissioning record and repeated beginnings can add to it: the mean and the daily cycle of every node are removed before the correlation, the hours follow from the candidate start, the order of the segments is used, and several beginnings are compared by the summed score of all segments against the mean of the others."""
import os, ctypes, numpy as np
from core import *; from core import _p
from baselines import feasible, u8
S_ = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seqrec_c.so'))


def prepare(segs, N, per, h0, P, cycle=True):
    """Deviation of every segment from the daily cycle of its node, for every hour at which it could begin."""
    pT = len(P); H = basis(pT, (h0 - pT) % per, per, 2); C = P.shape[2]; B = np.zeros((N, 5, C))
    for n in range(N):
        for c in range(C):
            v = np.isfinite(P[:, n, c]); B[n, :, c] = np.linalg.solve(H[v].T @ H[v] + .1 * np.eye(5), H[v].T @ P[v, n, c]) if v.sum() > 48 else 0
    if not cycle: B[:, 1:] = 0
    H2 = basis(2 * per + max(q['L'] for q in segs), 0, per, 2); F, O = [], []
    for q in segs:
        v = np.isfinite(q['y']); y = np.where(v, q['y'], 0.); O.append(f32(v.T)); F.append(f32(np.stack([np.where(v, y - H2[p:p + q['L']] @ B[q['n']], 0.).T for p in range(per)])))
    return F, O


def sequence(segs, T, N, per, h0, FO, order=True, neff=1., mino_h=3., first=0):
    F, O = FO; K = len(segs); C = F[0].shape[1]; mino = int(round(mino_h * per / 24)); nf = neff * per / 24; by = [[i for i in range(K) if segs[i]['n'] == n] for n in range(N)]; st = np.full(K, -1); placed = np.zeros(K, bool); S = np.full((K, T), -9., np.float32); A = np.zeros((T, C)); W = np.zeros((T, C)); k0 = first
    def score(j, a, b, M, w): S_.ncc_hour(C, int(segs[j]['L']), per, int(h0), _p(F[j]), _p(O[j]), T, _p(M), _p(w), int(a), int(b), mino, ctypes.c_float(nf), _p(S[j]))
    def ref(): return f32((A / np.maximum(W, 1)).T), f32((W > 0).all(1))
    def put(i, s):
        s = int(s); L = int(segs[i]['L']); st[i] = s; placed[i] = True; p = (h0 + s) % per; A[s:s + L] += F[i][p].T; W[s:s + L] += O[i].T; M, w = ref()
        for j in np.where(~placed)[0]:
            Lj = int(segs[j]['L']); a, b = max(0, s - Lj + 1), min(T - Lj + 1, s + L)
            if b > a: score(j, a, b, M, w)
    for i in range(K):
        if segs[i]['a']: put(i, segs[i]['t'])
    while not placed.all():
        Q = []
        for i in np.where(~placed)[0]:
            lo, hi = feasible(segs, by, i, placed, st, T) if order else (0, T - segs[i]['L'])
            if hi < lo: lo = hi = int(np.clip((lo + hi) // 2, 0, T - segs[i]['L']))
            v = S[i, lo:hi + 1]; s = int(v.argmax()); Q.append((float(v[s]), i, lo + s))
        Q.sort(reverse=True); b = Q[min(k0, len(Q) - 1)]; k0 = 0
        if b[0] <= -9: b = Q[0]
        if b[0] <= -9: i = b[1]; lo, hi = feasible(segs, by, i, placed, st, T) if order else (0, T - segs[i]['L']); b = (0, i, int(np.clip((lo + hi) // 2, 0, T - segs[i]['L'])))
        put(b[1], b[2])
    total = 0.                                                                       # every segment against the mean of all others at its place
    for i in range(K):
        s, L = int(st[i]), int(segs[i]['L']); p = (h0 + s) % per; A[s:s + L] -= F[i][p].T; W[s:s + L] -= O[i].T; M, w = ref(); score(i, s, s + 1, M, f32(W.min(1) > .5)); total += max(float(S[i, s]), 0.); A[s:s + L] += F[i][p].T; W[s:s + L] += O[i].T
    return st, total


RANKS = (0, 1, 2, 4, 8, 16, 32, 64)
def several(segs, T, N, per, h0, P, starts=RANKS, cycle=True, **k):
    FO = prepare(segs, N, per, h0, P, cycle); return [sequence(segs, T, N, per, h0, FO, first=j, **k) for j in starts]
