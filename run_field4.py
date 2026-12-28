"""Field from the placements of each method: the same smoother and node responses for all, so that only the placements differ. Error against the field with true clocks."""
import sys, json, os, numpy as np
from exp import *
out = open('results_ts/v4/field.jsonl', 'w'); NM = {'Time-SLAM': 'results_ts/v4/place/{}_{}_{}.npz', 'DDTS + order': 'results_ts/place_base/greedy+_{}_{}_{}.npz', 'Tree + order': 'results_ts/place_base/mst+_{}_{}_{}.npz'}


def field(segs, starts, use, T, N, h0, hy):
    q2 = [dict(q, t=int(s), a=True) for q, s in zip(segs, starts)]; pb = Problem(q2, T, N, h0, hy); C = hy['C']; z = lambda *s: np.zeros(s); hn = z(N, T, C); mu, P, V = pb.field(z(T, C, C), z(T, C), z(T, C, C), z(T, C)); phi = hy['phi']; whit = lambda x: np.vstack([x[:1], x[1:] - phi * x[:-1]])
    vw = [pb.view(mu, P, V, hn[n]) for n in range(N)]
    for it in range(4):
        J, h, JL, hL = z(T, C, C), z(T, C), z(T, C, C), z(T, C)
        for i, q in enumerate(q2):
            if use[i]: pb.add(i, q['t'], 1., vw[q['n']], hn[q['n']], f64(pb.mt + whit(hn[q['n']])), J, h, JL, hL)
        mu, P, V = pb.field(J, h, JL, hL)
        for n in range(N):
            I = [i for i in pb.by[n] if use[i]]
            if not I: continue
            for c in range(C):
                t = np.concatenate([np.arange(q2[i]['t'], q2[i]['t'] + q2[i]['L']) for i in I]); y = np.concatenate([q2[i]['y'][:, c] for i in I]); r = y - pb.m[t, c] - mu[t, c]; ok = np.isfinite(r); H = pb.H[t][ok]; hn[n, :, c] = pb.H @ np.linalg.solve(H.T @ H + np.diag(1. / np.r_[hy['vb'][c], [hy['vh'][c]] * 4]) * hy['Se'][c], H.T @ r[ok])
            vw[n] = pb.view(mu, P, V, hn[n])
    return pb.m + mu


for a in (.02, 1):
    for r in range(8):
        for n in ORDER:
            segs0, T, N, h0, hy, Z, P = case(n, r); segs = anchors(segs0, 100 * ORDER.index(n) + r, a); tr = np.array([q['t'] for q in segs]); al = np.ones(len(segs), bool); F0 = field(segs, tr, al, T, N, h0, hy); d = dict(net=n, rep=r, a=a); d['anchors only'] = np.sqrt(np.mean((field(segs, tr, np.array([q['a'] for q in segs]), T, N, h0, hy) - F0) ** 2, 0)).round(4).tolist()
            for m, f in NM.items():
                z = np.load(f.format(n, r, a)); s = z['est'] if 'est' in z.files else z[z.files[0]]; s = np.where([q['a'] for q in segs], tr, s); d[m] = np.sqrt(np.mean((field(segs, s, al, T, N, h0, hy) - F0) ** 2, 0)).round(4).tolist()
            out.write(json.dumps(d) + '\n'); out.flush(); print(d, flush=True)
print('ALL DONE')
