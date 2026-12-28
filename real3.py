"""The Lausanne archive in one piece: every segment after the first dated weeks up to the end of the archive, in steps of 20 min counted from the start of each segment. No true time is used before the evaluation."""
import numpy as np
from real2 import load, bridge
from core import *


def archive(first=61, last=187, step=20, least=3, nodes_most=32, cov_up=.3):
    d = load(); net, B, S = d['net']['LUCE'], d['B'], d['S']; ids = np.array(net['ids']); e0 = net['t'][0].value // 10**9 + first * 86400; per = 1440 // step; T = (last - first) * per; u = step * 60; X = net['X']; k = step // 10
    P0 = X[(first - 28) * 144:first * 144].astype(float); P0 = np.nanmean(P0.reshape(-1, k, *P0.shape[1:]), 1); med = np.nanmedian(P0, 1, keepdims=True); sc = np.nanmedian(np.abs(P0 - med), 0); bad = (sc > 4 * np.nanmedian(sc, 0)).any(1); Q = {}; short = {}
    for n, i_ in enumerate(ids):
        b = B[(B.id == i_) & (B['max'] > e0) & (B.start < e0 + T * u)].sort_values('start'); L = []; back = 0.; bo, ix, V = S[f'{i_}_boot'], S[f'{i_}_idx'], {v: S[f'{i_}_{v}'] for v in ('Ta', 'RH')}; short[n] = 0
        for q, st, mx, dt in zip(b.boot, b.start, b['max'], b.dt):
            a = max(0., np.ceil((e0 - st) / u)); s0 = (st - e0) / u + a; end = min((mx + dt - e0) / u, T); m = int(np.floor(end - s0))
            if end <= s0: continue
            if m >= least:
                u0, u1 = np.searchsorted(bo, q), np.searchsorted(bo, q, 'right'); j = np.floor(ix[u0:u1] * dt / u - a).astype(int); y = np.full((m, 2), np.nan)
                for c, (v, lo, hi) in enumerate((('Ta', -15, 40), ('RH', 5, 105))):
                    x = V[v][u0:u1].astype(float); w = (j >= 0) & (j < m) & np.isfinite(x) & (x > lo) & (x < hi); z = np.bincount(j[w], x[w], m); h = np.bincount(j[w], minlength=m); y[h > 0, c] = z[h > 0] / h[h > 0]
                y = bridge(y, 2)
                if np.isfinite(y[:, 0]).sum() >= least: L.append((s0, m, y, back))
            else: short[n] += 1
            back += end - s0
        Q[n] = L
    cov = np.isfinite(P0[..., 0]).mean(0); nb = np.array([len(Q[n]) for n in range(len(ids))]); up = np.array([sum(q[1] for q in Q[n]) for n in range(len(ids))]) / T; ok = (cov > .4) & (up > cov_up) & (nb >= 2) & ~bad; nodes = np.where(ok)[0]; nodes = nodes[np.argsort(-nb[nodes], kind='stable')][:nodes_most]
    P = P0[:, nodes]; hy = fit_hyper(P, 0, per); segs = []
    for n, i in enumerate(nodes):
        for j, (s0, m, y, back) in enumerate(Q[i]): segs.append(dict(n=n, k=j, t=min(int(round(s0)), T - m), s=s0, back=back, L=m, y=(y - hy['mu']) / hy['sd'], a=False))
    return segs, T, len(nodes), 0, hy, (P - hy['mu']) / hy['sd'], dict(per=per, step=step, up=up[nodes], ok=int(ok.sum()), short=sum(short[i] for i in nodes))


def draw(segs, i): m = int(np.random.default_rng(70000 + i).permutation(len(segs))[0]); return [dict(q, a=j == m) for j, q in enumerate(segs)]
