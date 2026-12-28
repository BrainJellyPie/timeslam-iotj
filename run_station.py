"""A dated station as the reference, in all five networks. Freiburg, Brussels, Lausanne: a station that is not a node of the case. Novi Sad and Beijing: one of the 12 nodes, drawn at random, is taken out of the network and serves as the station.
Limits of the period exact or uncertain by seven days on either side; the station delivers dated readings for the whole range."""
import sys, time, os
from exp3 import *; import exp
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/station_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'pad', 'm')); out = open(fn, 'a')
for pad, r, n in [j for i, j in enumerate((pad, r, n) for pad in (0, 7) for r in range(8) for n in ORDER) if i % nparts == part]:
    segs0, T0, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; k, d0, st, w, pv, nn, v, th = CFG[n]; X = exp.NETS[k]['X'][::th]; X = X if v is None else X[..., v]; t0 = int((d0 + int(r * st)) * per); rg = np.random.default_rng(7000 + r); pT = pv * per
    ok = [q for q in range(X.shape[1]) if np.isfinite(X[t0:t0 + T0, q]).any(-1).mean() > .85 and np.isfinite(X[t0 - pT:t0, q]).any(-1).mean() > .5]; used = rg.permutation(ok)[:nn].tolist(); rest = [q for q in ok if q not in used]
    o = pad * per; a, b = max(0, t0 - o), min(len(X), t0 + T0 + o); full = lambda q: np.vstack([np.full((a - (t0 - o), X.shape[2]), np.nan), X[a:b, q], np.full((t0 + T0 + o - b, X.shape[2]), np.nan)]); T = T0 + 2 * o
    if rest: ref = int(np.random.default_rng(300 + r).permutation(rest)[0]); S = [dict(q, t=q['t'] + o) for q in anchors(segs0, seed_of(n, r), 1)]; N2 = N
    else:
        j = int(np.random.default_rng(300 + r).permutation(N)[0]); ref = used[j]; S = [dict(q, n=q['n'] - (q['n'] > j), t=q['t'] + o) for q in segs0 if q['n'] != j]; S = anchors(S, seed_of(n, r), 1); N2 = N - 1
    y = (full(ref).astype(float) - hy['mu']) / hy['sd']; R = S + [dict(n=N2, k=0, t=0, L=T, y=y, a=True)]
    F = {'station only': lambda: solve(Problem(R, T, N2 + 1, h0, hy), joint=False, keep_post=False)['starts'], 'Time-SLAM + station': lambda: timeslam(Problem(R, T, N2 + 1, h0, hy))['starts']}
    if not rest and not pad: F['Time-SLAM'] = lambda: timeslam(Problem(S, T, N2, h0, hy))['starts']
    for m, f in F.items():
        if tuple(json.dumps(x) for x in (n, r, pad, m)) in done: continue
        t = time.time(); s = f()[:len(S)]; d = dict(net=n, rep=r, pad=pad, m=m, sec=round(time.time() - t, 1), **metrics(S, s, per)); out.write(json.dumps(d) + '\n'); out.flush(); print(pad, n, r, m, round(d['acc'], 3), d['sec'], flush=True)
print('ALL DONE', flush=True)
