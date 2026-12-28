"""Final placements with several candidate maps: the growth rules of Time-SLAM, but a segment that has entered the map keeps its start. The candidate is chosen by the same sum over the nodes."""
import inspect, numpy as np, core
from core import *
_s = inspect.getsource(core.solve)
def _r(a, b):
    global _s
    assert _s.count(a) == 1, (a, _s.count(a)); _s = _s.replace(a, b)
_r('def solve(pb,', 'def solve_fix(pb,'); _r("hist = []; phi = hy['phi']", "hist = []; frz = set(); phi = hy['phi']")
_r("if anc[i]: sc[a_, segs[i]['t']] = 0", "if anc[i] or i in frz: sc[a_, starts[i] if i in frz else segs[i]['t']] = 0")
_r("                if anc[i]: continue\n                new[i], conf[i]", "                if anc[i] or i in frz: continue\n                new[i], conf[i]")
_r("if not joint or it >= iters or (beta >= bmax * .999 and ch < .002 and (len(use) >= .98 * K or (support and relax))): break", "if len(frz) == len(free): break")
i0 = _s.index("        for i, r_ in zip(free, rk):"); i1 = _s.index("        stall = stall + 1")
_s = _s[:i0] + """        lf = [int(free[j]) for j in np.argsort(-rk) if free[j] not in frz]
        if support and it == 1 and (seed_top or not (anc.any() or frz)): lf = [lf[max(0, seed_top - 1)]]
        elif support: ok = [i for i in lf if sup[i] >= support]; lf = (ok or lf)[:max(1, int(round(grow * K)))]
        else: lf = lf[:max(1, int(round(grow * K)))]
        frz.update(lf); use.update({i: [(int(starts[i]), 1.)] for i in frz})
""" + _s[i1:]
_r("beta = bmax * min(1., beta0 + (1 - beta0) * it / max(1, iters * .5)) if joint else bmax", "beta = 1.")
exec(_s)
HF = [dict(support=.6), dict(support=.5), dict(support=.6, seed_top=1), dict(), dict(support=.25), dict(support=.5, seed_top=2)]


def score_map(pb, st): return solve(pb, init=np.asarray(st), beta0=1., iters=1, keep_post=False)['evidence']


def final_maps(pb, grow=.02):
    segs, per = pb.segs, pb.hy['per_day']; anc = [i for i, q in enumerate(segs) if q['a']]; free = [i for i, q in enumerate(segs) if not q['a']]; R = []
    for j, h in enumerate((3, 0, 1, 2, 4, 5)):
        R.append(solve_fix(pb, grow=grow, keep_post=False, **HF[h])['starts'])
        if j == 1 and len(anc) >= 2 and np.mean(np.abs(R[0] - R[1])[free] <= 3 * per // 24) >= .95: break
    else:
        p0 = Problem([dict(q, a=False) for q in segs], pb.T, pb.N, pb.h0, pb.hy)
        for h in (0, 5, 3): s = solve_fix(p0, grow=grow, keep_post=False, **HF[h])['starts']; d = int(np.median([segs[i]['t'] - s[i] for i in anc])); s = np.clip(s + d, 0, [pb.T - q['L'] for q in segs]); s[anc] = [segs[i]['t'] for i in anc]; R.append(s)
    e = [score_map(pb, s) for s in R]; return R, e
