"""Two conditions of the operating range that need more than another setting of the simulated reboots: a commissioning record that ends 90 or 180 days before the test period, and reboots that follow a structure
(nodes that are up only in the daytime; outages that hit half or all of the nodes at the same time)."""
import exp; from exp3 import *; from noise_check import adapt


def older(name, rep, lag):
    """The case of the main test, with the parameters taken from a record that ends lag days before the test period."""
    segs, T, N, h1, hy, Z, P = exp.case(name, rep); k, d0, st, w, pv, n, v, th = CFG[name]; net = exp.NETS[k]; X = net['X'][::th] if th > 1 else net['X']; X = X if v is None else X[..., v]; per = net['per_day'] // th; t0 = int((d0 + int(rep * st)) * per); a = t0 - (lag + pv) * per
    if a < 0: return None
    r = np.random.default_rng(7000 + rep); pT = pv * per; ok = [q for q in range(X.shape[1]) if np.isfinite(X[t0:t0 + T, q]).any(-1).mean() > .85 and np.isfinite(X[t0 - pT:t0, q]).any(-1).mean() > .5]; nodes = r.permutation(ok)[:n]
    P2 = X[a:a + pT, nodes].astype(float); tt = net['t'][::th][a]; h0 = tt.hour * per // 24 + tt.minute * per // 1440
    if (np.isfinite(P2).any(-1).mean(0) < .3).any(): print('few data in the older record', name, rep, lag, np.isfinite(P2).any(-1).mean(0).round(2).tolist(), flush=True)
    keep = np.isfinite(P2).all(-1).mean(0) > .1; hy2 = fit_hyper(P2[:, keep], h0, per); Z2 = ((Z * hy['sd'] + hy['mu']) - hy2['mu']) / hy2['sd']
    S2 = [dict(q, y=Z2[q['t']:q['t'] + q['L'], q['n']].copy()) for q in segs]; hy2, s = adapt(hy2, S2, (P2 - hy2['mu']) / hy2['sd'], FLOOR); print('excess noise', name, rep, lag, np.round(s, 2).tolist(), flush=True); return S2, T, N, h1, hy2, Z2


def structured(Z, seed, per, h0, f, x):
    r = np.random.default_rng(seed); T, N, C = Z.shape; s = per / 24; S = [[] for _ in range(N)]
    if f == 'day':                                                           # up from the morning for about ten hours, one day in four without power
        for n in range(N):
            m = r.uniform(6, 9)
            for d in range(T // per + 1):
                if r.random() < .25: continue
                a = int(round((d * 24 + m + r.normal(0, .75)) * s)) - h0; L = int(round(np.clip(r.normal(10, 2), 4, 14) * s)); S[n].append((a, L))
    else:                                                                    # outages of the main setting that hit a share x of the nodes at once; every node has the same mean number of outages
        ev = []; t = int(r.integers(0, per))
        n_ev = 1 / x
        while t < T: ev.append(t); t += max(1, int(r.exponential((36 + 8) / n_ev) * s))
        for n in range(N):
            up = 0; cut = []
            for e in ev:
                if r.random() < x: a = e + int(r.integers(0, 2)); cut.append((a, a + 1 + int(r.exponential(8) * s) if x < 1 else None))
            t = 0
            for a, b in cut:
                if b is None: b = a + 1 + int(np.random.default_rng([seed, a // 3]).exponential(8) * s)
                if a > t: S[n].append((t, a - t))
                t = max(t, b)
            if t < T: S[n].append((t, T - t))
    segs = []
    for n in range(N):
        k = 0
        for a, L in S[n]:
            if a < 0: L += a; a = 0
            L = min(L, T - a)
            if L >= 4: segs.append(dict(n=n, k=k, t=a, L=L, y=Z[a:a + L, n].copy(), a=False)); k += 1
    return segs
