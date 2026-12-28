"""Kernels of the comparison methods (base.cpp) against the same formulas in numpy, on data with missing readings."""
import json, sys, numpy as np, ctypes
from exp import *; import baselines as B
G = json.load(open('results_ts/tuned.json'))
def ref_pair(a, b, mo, nf):
    La, Lb = len(a), len(b); mo = min(mo, La, Lb); out = []
    for o in range(-(Lb - mo), La - mo + 1):
        s, e = max(0, o), min(La, o + Lb); z = 0
        for c in range(a.shape[1]):
            x, y = a[s:e, c], b[s - o:e - o, c]; k = np.isfinite(x) & np.isfinite(y); m = k.sum()
            if m < 4: continue
            x, y = x[k].astype(float), y[k].astype(float); r = ((x * y).sum() - x.sum() * y.sum() / m) / np.sqrt(((x * x).sum() - x.sum()**2 / m + 1e-6) * ((y * y).sum() - y.sum()**2 / m + 1e-6)); z += np.arctanh(np.clip(r, -.9999, .9999)) * np.sqrt(max(m / nf - 1, .1))
        out.append((z, o))
    z = np.array([v[0] for v in out]); i = int(z.argmax()); return z[i], out[i][1]
for n, r in (('Brussels', 3), ('Beijing AQ', 2), ('Freiburg', 1)):
    s0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; s = anchors(s0, 100 * ORDER.index(n) + r, .02); nan = np.mean([np.isnan(q['y']).mean() for q in s0])
    g = G['mst+']; Sc, Of = B.pairs(s0, per, **g); rg = np.random.default_rng(0); d = []; same = []
    for _ in range(150):
        i, j = sorted(rg.integers(0, len(s0), 2))
        if s0[i]['n'] == s0[j]['n']: continue
        z, o = ref_pair(s0[i]['y'], s0[j]['y'], int(g['mino_h'] * per / 24), g['neff'] * per / 24); d.append(abs(z - Sc[i, j])); same.append(o == Of[i, j])
    print(n, r, f'missing {100 * nan:.1f} %', 'pair score |error| max %.4f median %.5f' % (max(d), np.median(d)), 'same offset %d/%d' % (sum(same), len(same)), flush=True)
    M = np.nan_to_num(np.nanmean(Z, 1)).T.astype(np.float32).copy(); W = np.ones(T, np.uint8); W[T // 3:T // 3 + 40] = 0; e = []
    for i in range(0, len(s0), max(1, len(s0) // 25)):
        y = s0[i]['y']; L = len(y); out = np.zeros(T, np.float32); B.B_.ncc_ref(y.shape[1], L, B._p(B.f32(y)), T, B._p(B.f32(M)), B._p(W), 0, T - L + 1, 6, ctypes.c_float(3 * per / 24), B._p(out))
        for t0 in rg.integers(0, T - L + 1, 8):
            z = 0; any_ = False
            for c in range(y.shape[1]):
                k = np.isfinite(y[:, c]) & (W[t0:t0 + L] > 0); m = k.sum()
                if m < min(6, L): continue
                a, b = y[k, c].astype(float), M[c, t0:t0 + L][k].astype(float); q = ((a * b).sum() - a.sum() * b.sum() / m) / np.sqrt(((a * a).sum() - a.sum()**2 / m + 1e-6) * ((b * b).sum() - b.sum()**2 / m + 1e-6)); z += np.arctanh(np.clip(q, -.9999, .9999)) * np.sqrt(max(m / (3 * per / 24) - 1, .1)); any_ = True
            e.append(abs((z if any_ else -9) - out[t0]))
    print('   reference score |error| max %.4f median %.5f' % (max(e), np.median(e)), {m: round(metrics(s, y, per)['acc'], 4) for m, y in {'greedy+': B.greedy(s, T, N, per, True, **G['greedy+']), 'mst+': B.mst(s, T, N, Sc, Of, True)}.items()}, flush=True)
