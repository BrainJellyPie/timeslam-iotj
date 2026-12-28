"""Real reboot schedules without any use of true time. The readings of a segment are averaged over 10 min counted from the start of that segment, and only
physical limits are applied to them. Nodes with a broken sensor are found on the commissioning record. src: Lausanne (own readings) or Brussels (own readings under the Lausanne schedule)."""
import os, pickle, numpy as np, pandas as pd
from core import *
C_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache/'); PER = 144; START = [61 + 21 * i for i in range(6)]; _c = {}


def load():
    if not _c: _c['net'] = pickle.load(open(C_ + 'nets.pkl', 'rb')); _c['B'] = pd.read_csv(C_ + 'luce_boots.csv'); _c['S'] = np.load(C_ + 'luce_series.npz'); _c['B'] = _c['B'][(_c['B'].dt - 29.3).abs() < .1]
    return _c


def bridge(y, most=4):
    for c in range(y.shape[1]):
        v = np.isfinite(y[:, c]); i = np.where(v)[0]
        if len(i) > 1: f = np.interp(np.arange(len(y)), i, y[i, c]); g = np.where(~v)[0]; nx = np.searchsorted(i, g); u = (nx > 0) & (nx < len(i)); g, nx = g[u], nx[u]; g = g[i[nx] - i[nx - 1] <= most]; y[g, c] = f[g]
    return y


def period(w, least=3):
    """Nodes and segments of one Lausanne period: start in steps of 10 min after the start of the period (a real number), length in full steps."""
    d = load(); net, B, S = d['net']['LUCE'], d['B'], d['S']; ids = np.array(net['ids']); d0 = START[w]; e0 = net['t'][0].value // 10**9 + d0 * 86400; T = 21 * PER; X = net['X']; P0 = X[(d0 - 28) * PER:d0 * PER].astype(float); med = np.nanmedian(P0, 1, keepdims=True); sc = np.nanmedian(np.abs(P0 - med), 0); bad = (sc > 4 * np.nanmedian(sc, 0)).any(1)
    Q = {}; full = {}
    for n, k in enumerate(ids):
        b = B[(B.id == k) & (B['max'] > e0) & (B.start < e0 + T * 600)].sort_values('start'); L = []; back = 0.; bo, ix, V = S[f'{k}_boot'], S[f'{k}_idx'], {v: S[f'{k}_{v}'] for v in ('Ta', 'RH')}; lo_ = {int(q): (np.searchsorted(bo, q), np.searchsorted(bo, q, 'right')) for q in b.boot}
        for q, st, mx, dt in zip(b.boot, b.start, b['max'], b.dt):
            a = max(0., np.ceil((e0 - st) / 600)); s0 = (st - e0) / 600 + a; end = min((mx + dt - e0) / 600, T); m = int(np.floor(end - s0))
            if end > s0: 
                if m >= least:
                    u0, u1 = lo_[int(q)]; j = np.floor(ix[u0:u1] * dt / 600 - a).astype(int); y = np.full((m, 2), np.nan)
                    for c, (v, lo, hi) in enumerate((('Ta', -15, 40), ('RH', 5, 105))):
                        x = V[v][u0:u1].astype(float); u = (j >= 0) & (j < m) & np.isfinite(x) & (x > lo) & (x < hi); z = np.bincount(j[u], x[u], m); h = np.bincount(j[u], minlength=m); y[h > 0, c] = z[h > 0] / h[h > 0]
                    y = bridge(y)
                    if np.isfinite(y[:, 0]).sum() >= least: L.append((s0, m, y, back))
                back += end - s0
        Q[n] = L; full[n] = len(b)
    cov = np.isfinite(P0[..., 0]).mean(0); nb = np.array([len(Q[n]) for n in range(len(ids))]); up = np.array([sum(q[1] for q in Q[n]) for n in range(len(ids))]) / T; ok = (cov > .4) & (up > .3) & (nb >= 2) & ~bad; nodes = np.where(ok)[0]; nodes = nodes[np.argsort(-nb[nodes], kind='stable')][:32]
    return P0[:, nodes], [Q[n] for n in nodes], e0, int(sum(full[n] for n in nodes))


def problem(w, src='Lausanne', pad=0):
    P, Q, e0, allb = period(w); T = 21 * PER
    if src == 'Brussels':
        net = load()['net']['WOW-BE']; X = net['X'][..., :2].astype(float); d0 = 21 + int(round(w * 9.8)); r = np.random.default_rng(8000 + w); W = X[d0 * PER:(d0 + 21) * PER + 1]; P = X[(d0 - 21) * PER:d0 * PER]; ok = np.where((np.isfinite(W).all(-1).mean(0) > .85) & (np.isfinite(P).all(-1).mean(0) > .5))[0]; use = r.permutation(ok)[:len(Q)]; Q = Q[:len(use)]; P = P[:, use]; R = []
        for n, L in zip(use, Q):
            Z = []
            for s0, m, y, back in L: i = int(np.floor(s0)); f = s0 - i; z = (1 - f) * W[i:i + m, n] + f * W[i + 1:i + m + 1, n]; Z.append((s0, m, bridge(z), back))
            R.append(Z)
        Q = R
    hy = fit_hyper(P, 0, PER); segs = []; o = pad * PER
    for n, L in enumerate(Q):
        for k, (s0, m, y, back) in enumerate(L): segs.append(dict(n=n, k=k, t=min(int(round(s0)) + o, T + 2 * o - m), s=s0 + o, back=back + o, L=m, y=(y - hy['mu']) / hy['sd'], a=False))
    return segs, T + 2 * o, len(Q), 0, hy, (P - hy['mu']) / hy['sd'], allb


def draw(segs, w, i): m = int(np.random.default_rng(90000 + 500 + w + 1000 * i).permutation(len(segs))[0]); return [dict(q, a=j == m) for j, q in enumerate(segs)]
def err(segs, z): return np.array([abs(z[i] - q['s']) * 10. for i, q in enumerate(segs) if not q['a']])
