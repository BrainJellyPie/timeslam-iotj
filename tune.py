"""Settings of the comparison methods, chosen on the development periods only (the periods on which Time-SLAM was designed). Every method keeps the setting with the highest mean share within 1 h."""
import sys, json, time, pickle, itertools, numpy as np
from core import *; import baselines as B; from gnnsync import gnnsync
part = int(sys.argv[1]); nets = pickle.load(open('.cache/nets.pkl', 'rb')); out = open(f'results_ts/tune_{part}.jsonl', 'w'); D = lambda **k: [dict(zip(k, v)) for v in itertools.product(*k.values())]
CASES = [('Novi Sad', 24 * d, 45, 12, 1, i) for i, d in enumerate((40, 140, 250))] + [('Beijing AQ', 24 * d, 45, 12, 1, 3 + i) for i, d in enumerate((60, 250, 450))] + [('LUCE', 24 * 30, 28, 16, 6, 6), ('LUCE', 24 * 30, 28, 16, 6, 7)]
G1 = D(mino_h=(6., 8., 12., 24.), neff=(2., 4.)); G2 = D(q=(.97, .99, .997), kn=(1, 3, 6)); GT = D(temp=(.1, .3, 1., 3.))
for c, (nm, t0, days, N, th, sd) in enumerate(CASES):
    if c % 2 != part: continue
    v = [0, 1] if nm == 'LUCE' else None; segs0, T, N, h0, hy, Z, P = build(nets[nm], t0, days, 28, sd, N, var=v, thin=th); per = hy['per_day']; PR = {tuple(g.values()): B.pairs(segs0, per, **g) for g in G1}
    for a in (.02, .10):
        K = len(segs0); s = set(np.random.default_rng(500 + sd).permutation(K)[:max(1, round(a * K))].tolist()); segs = [dict(q, a=i in s) for i, q in enumerate(segs0)]; pb = Problem(segs, T, N, h0, hy); J = []
        for o in (False, True):
            p = '+' if o else ''; J += [('greedy' + p, g, lambda g=g, o=o: B.greedy(segs, T, N, per, o, **g)) for g in G1] + [('mst' + p, g, lambda g=g, o=o: B.mst(segs, T, N, *PR[tuple(g.values())], o)) for g in G1]
            for f in ('ncc', 'dtw', 'clim'): J += [(f + p, g, lambda g=g, o=o, f=f: getattr(B, f)(pb, o, **g)) for g in (GT if o else [{}])]
        for g in G2:
            for z in (dict(mino_h=8., neff=4.), dict(mino_h=24., neff=4.)):
                pr = PR[tuple(z.values())]; J += [(f, {**g, **z}, lambda f=f, g=g, pr=pr: getattr(B, f)(segs, T, *pr, per, **g)) for f in ('transync', 'cemp')]
                if g['kn'] == 3 or g['q'] == .997: J.append(('gnnsync', {**g, **z}, lambda g=g, pr=pr: gnnsync(segs, T, *pr, per, **g)))
        for m, g, f in J: t = time.time(); x = f(); out.write(json.dumps(dict(case=c, net=nm, a=a, m=m, g=g, sec=round(time.time() - t, 2), **metrics(segs, x, per))) + '\n'); out.flush()
        print(nm, t0, a, time.strftime('%H:%M:%S'), flush=True)
print('ALL DONE')
