"""Time information per hour of record: mean squared distance between the whitened field and its copy at shifts of 1 to 96 h, for a map with true clocks (supplement, Section S-II). First four test periods of every network -> results_ts/theory_info.json"""
import json, numpy as np
from exp import *
INFO = {}
for name in ORDER:
    for rep in range(4):
        segs, T, N, h0, hy, Z, P = case(name, rep); per = 24; C = hy['C']
        full = [dict(n=n, k=0, t=0, L=T, y=Z[:, n], a=True) for n in range(N)]; pb = Problem(full, T, N, h0, hy); z = lambda *s: np.zeros(s); hn = z(N, T, C); mu0, P0, V0 = pb.field(z(T, C, C), z(T, C), z(T, C, C), z(T, C)); vw = [pb.view(mu0, P0, V0, hn[n]) for n in range(N)]; phi = hy['phi']; H = pb.H
        whit = lambda x: np.vstack([x[:1], x[1:] - phi * x[:-1]])
        for it in range(4):                                                # map and node responses with the true clocks
            J, h, JL, hL = z(N, T, C, C), z(N, T, C), z(N, T, C, C), z(N, T, C)
            for n in range(N): pb.add(n, 0, 1., vw[n], hn[n], f64(pb.mt + whit(hn[n])), J[n], h[n], JL[n], hL[n])
            for n in range(N):
                mu, Pp, V = pb.field(*[x.sum(0) - x[n] for x in (J, h, JL, hL)])
                for c in range(C):
                    r = Z[:, n, c] - pb.m[:, c] - mu[:, c]; ok = np.isfinite(r); hn[n, :, c] = H @ np.linalg.solve(H[ok].T @ H[ok] + np.eye(5) * 1e-1, H[ok].T @ r[ok])
                vw[n] = pb.view(mu, Pp, V, hn[n])
                if it == 3 and n == 0: Sm = pb.Su * hy['nu'] / max(hy['nu'] - 2, 1) + V[T // 4:3 * T // 4].mean(0)
        p = pb.m + pb.field(*[x.sum(0) for x in (J, h, JL, hL)])[0]; Wt = np.linalg.cholesky(np.linalg.inv(Sm)).T; w = whit(p) @ Wt.T; w[0] = w[1]
        INFO.setdefault(name, []).append([float(((w[d:] - w[:-d]) ** 2).sum(1).mean()) for d in range(1, 97)]); print(name, rep, 'information per hour at 6 and 24 h', np.round([INFO[name][-1][5], INFO[name][-1][23]], 3), flush=True)
json.dump(INFO, open('results_ts/theory_info.json', 'w'))
print('ALL DONE', flush=True)
