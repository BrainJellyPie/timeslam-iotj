"""Time-SLAM: joint inference of the start time of every boot segment and of the shared environmental field.

Model   field      x_t = a x_{t-1} + w_t around a daily climatology m(hour), w ~ N(0, Q)
        node       y_nk[j] = m + x_{s+j} + H(s+j) theta_n + e_j,  e_j = phi e_{j-1} + u_j, u ~ Student-t(0, Su, nu)
        clock      starts of one node are ordered; the gap follows a mixture of geometric laws learned from the data
Inference  whitened likelihood of every segment at every start (leave-one-node-out map) -> semi-Markov forward-backward
        -> confident segments become keyframes -> state-space smoother of the field -> node response -> repeat
"""
import os, ctypes, numpy as np
_d = os.path.dirname(os.path.abspath(__file__)); K_ = ctypes.CDLL(os.path.join(_d, 'kern.so')); K_.fwdbwd.restype = K_.fwdbwd_fast.restype = ctypes.c_double
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
f32 = lambda a: np.ascontiguousarray(a, np.float32); f64 = lambda a: np.ascontiguousarray(a, np.float64); i32 = lambda a: np.ascontiguousarray(a, np.int32)
GAP_H = np.array([0.0, 1.0, 4.0, 12.0, 48.0, 200.0]); GAP_W = np.array([.10, .15, .25, .25, .15, .10])


def basis(T, h0, per_day, nh=2):
    w = 2 * np.pi * (np.arange(T) + h0) / per_day
    return np.stack([np.ones(T)] + [f(k * w) for k in range(1, nh + 1) for f in (np.cos, np.sin)], 1)


def fit_hyper(P, h0, per_day, colored=True, student=True):
    """All parameters of the model from a commissioning record P (time, node, variable) whose clocks were right."""
    T, N, C = P.shape; g = np.nanmean(P - np.nanmean(P, 0, keepdims=True), 1) + np.nanmean(P, (0, 1)); B = np.nanmean(P - g[:, None], 0)
    for c in range(C):
        q = np.isfinite(g[:, c]); g[:, c] = np.interp(np.arange(T), np.where(q)[0], g[q, c])
    mu, sd = g.mean(0), g.std(0); g = (g - mu) / sd; Z = (P - mu) / sd; B = B / sd
    H3 = basis(T, h0, per_day, 3); th = np.linalg.lstsq(H3, g, rcond=None)[0]; x = g - H3 @ th
    a = np.clip([(x[1:, c] * x[:-1, c]).sum() / (x[:-1, c] ** 2).sum() for c in range(C)], .5, .9995); w = x[1:] - a * x[:-1]; Q = np.cov(w.T).reshape(C, C) + 1e-8 * np.eye(C)
    P0 = np.maximum(x.var(0) * 1.5, np.diag(Q) / (1 - a ** 2)); H = basis(T, h0, per_day, 2); E = Z - g[:, None]; TH = np.zeros((N, 5, C)); f = N / max(N - 1, 1)
    for n in range(N):
        for c in range(C):
            q = np.isfinite(E[:, n, c])
            if q.sum() > 50: TH[n, :, c] = np.linalg.lstsq(H[q], E[q, n, c], rcond=None)[0]; E[:, n, c] -= H @ TH[n, :, c]
    phi = np.clip([np.nansum(E[1:, :, c] * E[:-1, :, c]) / np.nansum(E[:-1, :, c] ** 2 * np.isfinite(E[1:, :, c])) for c in range(C)], 0, .995)
    ph = phi if colored else phi * 0; U = (E[1:] - ph * E[:-1]).reshape(-1, C); ok = np.isfinite(U).all(1); U = U[ok] * np.sqrt(f); S0 = np.cov(U.T).reshape(C, C); best = None
    for nu in (3, 4, 5, 7, 10, 20, 50):                                                            # Student-t scale by EM for each candidate nu
        S = S0 * (nu - 2) / nu
        for _ in range(12): d = np.einsum('ij,jk,ik->i', U, np.linalg.inv(S), U); w_ = (nu + C) / (nu + d); S = (U * w_[:, None]).T @ U / len(U)
        from math import lgamma
        ll = lgamma((nu + C) / 2) - lgamma(nu / 2) - C / 2 * np.log(nu * np.pi) - .5 * np.linalg.slogdet(S)[1] - (nu + C) / 2 * np.log1p(np.einsum('ij,jk,ik->i', U, np.linalg.inv(S), U) / nu).mean()
        if best is None or ll > best[0]: best = (ll, nu, S)
    if not colored: phi = phi * 0
    if not student: best = (0, 200., np.cov(((E[1:] - phi * E[:-1]).reshape(-1, C)[np.isfinite((E[1:] - phi * E[:-1]).reshape(-1, C)).all(1)] * np.sqrt(f)).T).reshape(C, C))
    return dict(C=C, per_day=per_day, mu=mu, sd=sd, th=th, a=a, Q=Q, P0=P0, phi=phi, Su=best[2], nu=float(best[1]), Se=np.nanvar(E.reshape(-1, C), 0) * f, vb=np.maximum(np.nanvar(B, 0), 1e-3), vh=np.maximum((TH[:, 1:] ** 2).mean((0, 1)), 1e-4))


def simulate(Z, seed, per_day, up_h=36., down_h=8., min_h=6., anch=.05, anchors=None, up='exp', down='exp'):
    """Cut the record of every node at random reboots. Returns the segments in boot order; a few keep one true time."""
    r = np.random.default_rng(seed); T, N, C = Z.shape; s = per_day / 24; segs = []; mL = int(round(min_h * s))
    U = {'exp': lambda: r.exponential(up_h - min_h), 'lognormal': lambda: r.lognormal(np.log(up_h - min_h) - .5, 1.), 'fixed': lambda: up_h - min_h}[up]
    G = {'exp': lambda: r.exponential(down_h), 'lognormal': lambda: r.lognormal(np.log(down_h) - 1.125, 1.5), 'mix': lambda: r.exponential(down_h / 8) if r.random() < .8 else r.exponential(down_h * 4.2)}[down]
    for n in range(N):
        t = int(r.integers(0, per_day)); k = 0
        while t < T - mL:
            L = min(int(round((min_h + U()) * s)), T - t)
            if L < mL: break
            segs.append(dict(n=n, k=k, t=t, L=L, y=Z[t:t + L, n].copy(), a=False)); k += 1; t += L + 1 + int(G() * s)
    m = anchors if anchors is not None else max(1, int(round(anch * len(segs))))
    for i in r.permutation(len(segs))[:m]: segs[i]['a'] = True
    return segs


class Problem:
    def __init__(self, segs, T, N, h0, hy):
        self.segs, self.T, self.N, self.h0, self.hy = segs, T, N, h0, hy; C = self.C = hy['C']; self.K = len(segs); phi = hy['phi']
        self.m = basis(T, h0, hy['per_day'], 3) @ hy['th']; self.mt = np.vstack([self.m[:1], self.m[1:] - phi * self.m[:-1]]); self.H = basis(T, h0, hy['per_day'], 2)
        self.by = [[i for i in range(self.K) if segs[i]['n'] == n] for n in range(N)]; self.by = [sorted(b, key=lambda i: segs[i]['k']) for b in self.by]
        Pt = {}; self.w = []
        for q in segs:
            y = q['y'].astype(float); v = np.isfinite(y); yt = np.zeros_like(y); yt[1:] = y[1:] - phi * y[:-1]; ok = np.zeros_like(v); ok[1:] = v[1:] & v[:-1]; yt[~ok] = 0
            code = (ok * (1 << np.arange(C))).sum(1); pat = np.array([Pt.setdefault(int(c), len(Pt)) if c else -1 for c in code]); lv = next((j for j in range(len(y)) if v[j].any()), None)
            self.w.append((f32(yt), i32(pat), lv, None if lv is None else np.where(v[lv], y[lv], np.nan)))
        self.pats = [np.array([(c >> b) & 1 for b in range(C)], bool) for c in Pt]; self.dim = i32([p.sum() for p in self.pats]); self.setS(1.)

    def setS(self, kappa):
        self.kappa = kappa; C = self.C; self.Su = self.hy['Su'] * kappa; R = np.zeros((len(self.pats), C, C))
        for i, p in enumerate(self.pats): R[np.ix_([i], p, p)] = np.linalg.inv(self.Su[np.ix_(p, p)])
        self.Ri = f64(R)

    def field(self, J, h, JL, hL):
        T, C, hy = self.T, self.C, self.hy; mu, P, V = np.zeros((T, C)), np.zeros((T, C, C)), np.zeros((T, C, C))
        K_.smooth(C, T, _p(f64(hy['a'])), _p(f64(np.linalg.inv(hy['Q']))), _p(f64(np.diag(1 / hy['P0']))), _p(f64(hy['phi'])), _p(f64(J)), _p(f64(h)), _p(f64(JL)), _p(f64(hL)), _p(mu), _p(P), _p(V))
        return mu, P, V

    def view(self, mu, P, V, hn):
        """Predicted whitened mean and scale of one node: p~_t, precision and log-determinant for every pattern of present variables."""
        T, C = self.T, self.C; p = self.m + mu + hn; pt = np.vstack([p[:1], p[1:] - self.hy['phi'] * p[:-1]]); M = np.zeros((len(self.pats), C * C, T), np.float32); ld = np.zeros((len(self.pats), T), np.float32); K_.view(C, T, len(self.pats), _p(i32(np.array(self.pats))), _p(f64(self.Su)), _p(f64(V)), _p(M), _p(ld))
        return p, f32(pt.T), M, ld, np.stack([P[:, c, c] for c in range(C)], 1) + self.hy['Se'] * self.kappa

    def score(self, i, vw, lo=0, hi=None):
        p, pt, M, ld, lv_var = vw; q = self.segs[i]; yt, pat, lv, y0 = self.w[i]; T, L = self.T, q['L']; out = np.full(T, -1e18, np.float32); E = T - L + 1; hi = E if hi is None else min(hi, E); lo = max(lo, 0)
        if hi <= lo: return out.astype(float)
        o = np.zeros(E, np.float32); K_.score(self.C, L, _p(yt), _p(pat), T, lo, hi, _p(pt), _p(M), _p(ld), ctypes.c_float(self.hy['nu']), _p(self.dim), _p(o))
        if lv is not None:
            s = np.arange(lo, hi) + lv
            for c in np.where(np.isfinite(y0))[0]: o[lo:hi] -= (.5 * np.log(lv_var[s, c]) + 2.5 * np.log1p((y0[c] - p[s, c]) ** 2 / lv_var[s, c] / 4)).astype(np.float32)
        out[lo:hi] = o[lo:hi]; return out.astype(float)

    def add(self, i, s, w, vw, hn, hnt, J, h, JL, hL):
        yt, pat, lv, y0 = self.w[i]; p, pt, M, ld, _ = vw
        K_.accum(self.C, self.segs[i]['L'], _p(yt), _p(pat), self.T, int(s), ctypes.c_double(w), _p(pt), _p(M), _p(self.Ri), _p(hnt), ctypes.c_float(self.hy['nu']), _p(self.dim), _p(J), _p(h))
        if lv is not None:
            for c in np.where(np.isfinite(y0))[0]: r = w / (self.hy['Se'][c] * self.kappa + .25 * self.hy['vb'][c]); JL[s + lv, c, c] += r; hL[s + lv, c] += r * (y0[c] - self.m[s + lv, c] - hn[s + lv, c])

    def chain(self, sc, I, lw, lr):
        post = np.zeros((len(I), self.T)); Z = K_.fwdbwd_fast(len(I), self.T, _p(f64(sc)), _p(i32([self.segs[i]['L'] for i in I])), len(lw), _p(f64(lw)), _p(f64(lr)), _p(post)); return post, Z


def gap_law(per_day, w): r = np.where(GAP_H > 0, 1 - 1 / (1 + GAP_H * per_day / 24), 1e-12); return np.log(w) + np.log1p(-r), np.log(r)


def window_mass(post, r):
    p = np.exp(np.clip(post, -700, 0)); c = np.cumsum(np.pad(p, (r + 1, r)), 0); m = c[2 * r + 1:] - c[:-2 * r - 1]; b = int(m.argmax()); lo, hi = max(0, b - r), min(len(p), b + r + 1); return lo + int(p[lo:hi].argmax()), float(min(1., m[b]))


def solve(pb, order=True, joint=True, cavity=True, colored=True, soft=True, learn_gap=True, node_resp=True, iters=24, grow=.06, beta0=.35, gate=.6, seed=None, drop=0., init=None, win=None, support=0., seed_top=0, bmax=1., tol_h=1., verbose=False, keep_post=True, fixed_gap=None, raw=False):
    """One hypothesis. Returns starts, confidence, posterior, field and the leave-one-node-out log evidence."""
    segs, T, N, C, K, hy = pb.segs, pb.T, pb.N, pb.C, pb.K, pb.hy; per = hy['per_day']; tol = max(1, int(round(tol_h * per / 24))); rng = np.random.default_rng(seed); anc = np.array([q['a'] for q in segs]); free = np.where(~anc)[0]
    J, h, JL, hL = np.zeros((N, T, C, C)), np.zeros((N, T, C)), np.zeros((N, T, C, C)), np.zeros((N, T, C)); hn = np.zeros((N, T, C)); gw = GAP_W.copy() if fixed_gap is None else fixed_gap; starts = np.array([q['t'] if q['a'] else -1 for q in segs]); conf = anc.astype(float); post = [None] * K; rawsc = [None] * K
    flat = (np.zeros((T, C)), None, None); hist = []; phi = hy['phi']; Ht = np.vstack([0 * pb.H[:1], pb.H[1:]]); use = {i: [(segs[i]['t'], 1.)] for i in np.where(anc)[0]}
    if init is not None: init = np.clip(init, 0, [T - q['L'] for q in segs]); use.update({i: [(int(init[i]), 1.)] for i in free if init[i] >= 0}); starts = np.where(anc, starts, init)
    whit = lambda x: np.vstack([x[:1], x[1:] - phi * x[:-1]])
    mu0, P0, V0 = pb.field(J[0], h[0], JL[0], hL[0]); vp = np.stack([V0[T // 2, c, c] for c in range(C)]); sup = np.zeros(K); stall = 0; nuse = len(use); relax = False

    def refill(views):
        J[:] = 0; h[:] = 0; JL[:] = 0; hL[:] = 0; wh = [f64(pb.mt + whit(hn[n])) for n in range(N)]
        for i, ps in use.items():
            n = segs[i]['n']
            for s, w in ps: pb.add(i, s, w, views[n], hn[n], wh[n], J[n], h[n], JL[n], hL[n])

    views = [pb.view(mu0, P0, V0, hn[n]) for n in range(N)]; refill(views); Zs = np.zeros(N); it = 0
    while True:
        beta = bmax * min(1., beta0 + (1 - beta0) * it / max(1, iters * .5)) if joint else bmax; lw, lr = gap_law(per, gw); tot = [x.sum(0) for x in (J, h, JL, hL)]; new = starts.copy(); fl = []
        for n in range(N):
            I = pb.by[n]
            if not I: fl.append(None); continue
            A = [t_ - x[n] for t_, x in zip(tot, (J, h, JL, hL))] if cavity else tot; mu, P, V = pb.field(*A); vw = pb.view(mu, P, V, hn[n]); views[n] = vw; fl.append(mu); sc = np.full((len(I), T), -1e18); info = 1 - np.stack([V[:, c, c] / vp[c] for c in range(C)]).mean(0)
            for a_, i in enumerate(I):
                if anc[i]: sc[a_, segs[i]['t']] = 0
                elif win is not None and starts[i] >= 0: sc[a_] = pb.score(i, vw, starts[i] - win, starts[i] + win + 1)
                else: sc[a_] = pb.score(i, vw)
            if raw:
                for a_, i in enumerate(I): rawsc[i] = sc[a_].copy()
            sc = np.where(sc > -1e17, sc * beta, -1e18)
            if order: po, Zs[n] = pb.chain(sc, I, lw, lr)
            else:
                mx = sc.max(1, keepdims=True); lz = mx + np.log(np.exp(np.clip(sc - mx, -700, 0)).sum(1, keepdims=True)); po = sc - lz; Zs[n] = lz.sum()
            for a_, i in enumerate(I):
                if anc[i]: continue
                new[i], conf[i] = window_mass(po[a_], tol); post[i] = po[a_].astype(np.float32); sup[i] = info[new[i]:new[i] + segs[i]['L']].mean()
        ch = (np.abs(new - starts) > 0)[free].mean() if len(free) else 0; starts = new; hist.append((it, beta, ch, float(conf[free].mean()), float(Zs.sum()))) if len(free) else None
        if verbose: print(hist[-1], len(use), 'kappa %.2f' % pb.kappa, np.round(gw, 2), 'acc %.3f' % np.mean([abs(starts[i] - segs[i]['t']) <= tol for i in free]))
        it += 1
        if not joint or it >= iters or (beta >= bmax * .999 and ch < .002 and (len(use) >= .98 * K or (support and relax))): break
        frac = min(1., grow * (it + 1)); rk = conf[free] * (1 + .2 * np.minimum(1, np.array([segs[i]['L'] for i in free]) / per)); th = np.quantile(rk, 1 - frac) if frac < 1 else -1
        g_ = gate * (1 - max(0, it / iters - .6) / .4) if it > iters * .6 else gate
        use = {i: [(segs[i]['t'], 1.)] for i in np.where(anc)[0]}
        if support:                                                                        # map-supported growth: a new keyframe must overlap the part of the field that is already known
            if it == 1 and (seed_top or not len(use)): seeds = free[np.argsort(-rk)][[max(0, seed_top - 1)]]
            if it <= 4 and (seed_top or not anc.any()): use.update({int(i): [(int(starts[i]), 1.)] for i in seeds})
            th = -1; relax = relax or it > iters * .75
        for i, r_ in zip(free, rk):
            if support and not relax and sup[i] < support: continue
            if r_ < th or conf[i] < g_ or (drop and it < iters * .6 and rng.random() < drop): continue
            if soft: p = np.exp(np.clip(post[i], -700, 0)); s = np.where(p > .02)[0]; use[i] = [(a_, p[a_]) for a_ in s]
            else: use[i] = [(starts[i], 1.)]
        stall = stall + 1 if len(use) <= nuse else 0; nuse = len(use); relax = relax or stall >= 3; refill(views)
        if node_resp:
            tot = [x.sum(0) for x in (J, h, JL, hL)]
            for n in range(N):
                I = [i for i in pb.by[n] if i in use]
                if not I: continue
                mu = fl[n]; mw = whit(pb.m + mu); hw0 = whit(hn[n]); th_ = np.zeros((5, C))
                for c in range(C):
                    X, Y, W = [], [], []
                    for i in I:
                        s = starts[i]; yt, pat, lv, y0 = pb.w[i]; ok = np.array([pat[j] >= 0 and pb.pats[pat[j]][c] for j in range(len(pat))]); t_ = s + np.where(ok)[0]
                        if len(t_): X.append(pb.H[t_] - phi[c] * pb.H[t_ - 1]); r = yt[ok, c] - mw[t_, c]; Y.append(r); hw = r - hw0[t_, c]; W.append((hy['nu'] + 1) / (hy['nu'] + hw ** 2 / pb.Su[c, c]) / pb.Su[c, c])
                        if lv is not None and np.isfinite(y0[c]): X.append(pb.H[s + lv:s + lv + 1]); Y.append([y0[c] - pb.m[s + lv, c] - mu[s + lv, c]]); W.append([1 / (hy['Se'][c] * pb.kappa)])
                    if X: X, Y, W = np.vstack(X), np.concatenate(Y), np.concatenate(W); th_[:, c] = np.linalg.solve((X * W[:, None]).T @ X + np.diag(1 / np.r_[hy['vb'][c], [hy['vh'][c]] * 4]), (X * W[:, None]).T @ Y)
                hn[n] = pb.H @ th_
        if learn_gap and order and it >= 3:
            g = np.array([starts[b] - starts[a] - segs[a]['L'] for I in pb.by for a, b in zip(I[:-1], I[1:]) if conf[a] > .8 and conf[b] > .8]); g = g[g >= 0]
            if len(g) >= 10:
                r = np.exp(gap_law(per, np.ones(6))[1]); lp = np.log1p(-r)[None] + np.log(r)[None] * g[:, None]; w = gw.copy()
                for _ in range(20): R = np.exp(lp + np.log(w)); R /= R.sum(1, keepdims=True); w = (R.sum(0) + 10 * GAP_W) / (len(g) + 10)
                gw = w
    tot = [x.sum(0) for x in (J, h, JL, hL)]; mu, P, V = pb.field(*tot)
    return dict(starts=starts, conf=conf, post=post if keep_post else None, field=pb.m + mu, var=np.stack([P[:, c, c] for c in range(C)], 1), theta=hn, evidence=float(Zs.sum()), hist=hist, gw=gw, iters=it, raw=rawsc)


HYP = [dict(support=.6, gate=.8, iters=40), dict(support=.5, iters=40), dict(support=.6, gate=.8, iters=40, seed_top=1), dict(grow=.06, beta0=.35), dict(support=.25, iters=40, gate=.5), dict(support=.5, iters=40, seed_top=2), dict(grow=.04, beta0=.2, drop=.2)]


def retemper(pb, r, beta):
    """Posterior of every start under the final map with the likelihood raised to the power beta."""
    lw, lr = gap_law(pb.hy['per_day'], r['gw']); out = [None] * pb.K; tol = max(1, int(round(pb.hy['per_day'] / 24))); st, cf = r['starts'].copy(), r['conf'].copy()
    for n in range(pb.N):
        I = pb.by[n]
        if not I: continue
        sc = np.stack([np.where(r['raw'][i] > -1e17, r['raw'][i] * beta, -1e18) for i in I]); po, _ = pb.chain(sc, I, lw, lr)
        for a_, i in enumerate(I):
            out[i] = po[a_].astype(np.float32)
            if not pb.segs[i]['a']: st[i], cf[i] = window_mass(po[a_], tol)
    return st, cf, out


BETAS = np.array([1., .7, .5, .35, .25, .18, .12, .08])


def commission_temperature(P, h0, hy, seeds=(0, 1), sim=None):
    """Pick the likelihood power on the commissioning record, where the true times are known: reboots are drawn on that record,
    the segments are placed, and the power with the best mean log posterior of the true start is kept."""
    G = np.zeros(len(BETAS))
    for s in seeds:
        segs = simulate(P, 1000 + s, hy['per_day'], **{**dict(anch=.05), **(sim or {})}); pb = Problem(segs, P.shape[0], P.shape[1], h0, hy); r = solve(pb, init=np.array([q['t'] for q in segs]), beta0=1., grow=1., iters=4, raw=True); tol = max(1, hy['per_day'] // 24)
        for b, be in enumerate(BETAS): _, _, po = retemper(pb, r, be); G[b] += np.mean([np.log(max(1e-6, np.exp(np.clip(po[i][max(0, q['t'] - tol):q['t'] + tol + 1], -50, 0)).sum())) for i, q in enumerate(segs) if not q['a']])
    return float(BETAS[int(G.argmax())]), G / len(seeds)


def timeslam(pb, H=(0, 1, 2, 3, 4, 5, 6), seed=0, temper=None, early=True, free_max=3, **kw):
    """Several map-growing hypotheses; the one with the largest leave-one-node-out evidence is kept. With no anchor the whole map may also
    shift by one day; with at most three anchors some maps are grown without them and the anchors then close the loop.
    When the first two maps, grown by different rules, agree on 95 % of the segments, the search ends."""
    segs, per = pb.segs, pb.hy['per_day']; anc = [i for i, q in enumerate(segs) if q['a']]; na = len(anc); R = []; fin = dict(beta0=1., grow=1., iters=6, raw=True, keep_post=False); hs = [h for h in H if not (na == 0 and h == 2)]
    hs = [h for h in (0, 3) if h in hs] + [h for h in hs if h not in (0, 3)]; free = [i for i, q in enumerate(segs) if not q['a']]; tol = 3 * per // 24
    for j, h in enumerate(hs):
        R.append(solve(pb, seed=seed * 100 + h, keep_post=False, raw=True, **{**HYP[h], **kw}))
        if early and j == 1 and na >= 2 and np.mean(np.abs(R[0]['starts'] - R[1]['starts'])[free] <= tol) >= .95: na = 10 ** 6; break      # two different growth rules reached the same solution
    kf = {**kw, **fin}
    if na == 0:
        s0 = R[int(np.argmax([r['evidence'] for r in R]))]['starts']
        for d in (-per, per): R.append(solve(pb, init=np.clip(s0 + d, 0, pb.T - 1), **kf))
    elif na <= free_max:
        p0 = Problem([dict(q, a=False) for q in segs], pb.T, pb.N, pb.h0, pb.hy)
        for h in (0, 5, 3):
            if h not in H: continue
            r = solve(p0, seed=seed * 100 + 50 + h, keep_post=False, **{**HYP[h], **kw}); d = int(np.median([segs[i]['t'] - r['starts'][i] for i in anc])); R.append(solve(pb, init=np.clip(r['starts'] + d, 0, pb.T - 1), **kf))
    b = int(np.argmax([r['evidence'] for r in R])); r = R[b]; r['evidences'] = [x['evidence'] for x in R]; r['all_starts'] = [x['starts'] for x in R]; r['pick'] = b
    if temper: r['starts'], r['conf'], r['post'] = retemper(pb, r, temper)
    return r


def metrics(segs, starts, per_day, tol_h=1.):
    fr = [i for i, q in enumerate(segs) if not q['a']]; e = np.array([abs(starts[i] - segs[i]['t']) for i in fr]) * 24 / per_day; L = np.array([segs[i]['L'] for i in fr])
    return dict(acc=float((e <= tol_h + 1e-9).mean()), acc_data=float(L[e <= tol_h + 1e-9].sum() / L.sum()), mae=float(e.mean()), med=float(np.median(e)))


def build(net, t0, days, prev_days, seed, N=None, var=None, sim=None, nodes=None, thin=1, hyk=None):
    """Window [t0, t0+days) of a network, commissioning record just before it, simulated reboots."""
    X = net['X'][::thin] if thin > 1 else net['X']; per = net['per_day'] // thin; X = X if var is None else X[..., var]; T, pT = int(days * per), int(prev_days * per); t0 = int(t0); r = np.random.default_rng(seed)
    if nodes is None:
        ok = [n for n in range(X.shape[1]) if np.isfinite(X[t0:t0 + T, n]).any(-1).mean() > .85 and np.isfinite(X[t0 - pT:t0, n]).any(-1).mean() > .5]; nodes = r.permutation(ok)[:N or len(ok)]
    P = X[t0 - pT:t0, nodes].astype(float); W = X[t0:t0 + T, nodes].astype(float); tt = net['t'][::thin][t0 - pT]; h0 = tt.hour * per // 24 + tt.minute * per // 1440; hy = fit_hyper(P, h0, per, **(hyk or {})); h1 = (h0 + pT) % per
    Z = (W - hy['mu']) / hy['sd']; segs = simulate(Z, seed, per, **(sim or {})); return segs, T, len(nodes), h1, hy, Z, (P - hy['mu']) / hy['sd']
