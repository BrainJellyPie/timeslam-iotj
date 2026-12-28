"""Series behind two figures: one segment of Novi Sad as an example (results_ts/final/fig_example.npz) and the recovered field in one Beijing case (results_ts/final/fig7_series.npz; needs the placements of run_main4.py)."""
import os, numpy as np
import core, exp; from exp3 import *
os.makedirs('results_ts/final', exist_ok=True)

# ---- one segment: scores against the map of the anchor and of the whole network, probabilities with and without the order
segs0, T, N, h0, hy, Z, P = case('Novi Sad', 0); segs = anchors(segs0, seed_of('Novi Sad', 0), 1); pb = Problem(segs, T, N, h0, hy); per = hy['per_day']; x = timeslam(pb); raw = x['raw']; i = 163; q = segs[i]; n = q['n']; I = pb.by[n]; k = I.index(i)
first = solve(pb, joint=False, raw=True, keep_post=False, iters=1); score = lambda r: np.where(r[i] > -1e17, r[i], np.nan); r1, r2 = score(first['raw']), score(raw); alone = np.exp(np.nan_to_num(r2 - np.nanmax(r2), nan=-999)); alone /= alone.sum()
lw, lr = core.gap_law(per, x['gw']); sc = np.stack([np.where(raw[j] > -1e17, raw[j], -1e18) if not segs[j]['a'] else np.where(np.arange(T) == segs[j]['t'], 0., -1e18) for j in I]); po, _ = pb.chain(sc, I, lw, lr); order = np.exp(np.clip(po[k], -700, 0))
np.savez('results_ts/final/fig_example.npz', score_anchor=r1, score_map=r2, p_alone=alone, p_order=order, y=q['y'][:, 0] * hy['sd'][0] + hy['mu'][0], pred=(x['field'][:, 0] + x['theta'][n][:, 0]) * hy['sd'][0] + hy['mu'][0], true=q['t'], alone=int(np.nanargmax(r2)), L=q['L'], lo=x['starts'][I[k - 1]] + segs[I[k - 1]]['L'], hi=x['starts'][I[k + 1]], T=T)
print('example: true start', q['t'], 'highest score', int(np.nanargmax(r2)), 'with the order', int(order.argmax()), flush=True)

# ---- the field of one case: true clocks, anchors only, Time-SLAM with two standard deviations
name, rep = 'Beijing AQ', 5; segs0, T, N, h0, hy, Z, P = exp.case(name, rep); segs = anchors(segs0, seed_of(name, rep), .02); pb = Problem(segs, T, N, h0, hy); g = lambda v: np.exp(v * hy['sd'][0] + hy['mu'][0])       # fine particles enter as logarithms
true = solve(pb, init=np.array([q['t'] for q in segs]), beta0=1., grow=1., gate=0., iters=4, keep_post=False)['field'][:, 0]; anchored = solve(pb, joint=False, keep_post=False)['field'][:, 0]; z = np.load(f'results_ts/v4/place/{name}_{rep}_0.02.npz'); f, s = z['field'][:, 0], np.sqrt(z['var'][:, 0])
np.savez_compressed('results_ts/final/fig7_series.npz', beijing_day=np.arange(T) / 24, beijing_low=g(f - 2 * s), beijing_high=g(f + 2 * s), beijing_anchored=g(anchored), beijing_true=g(true), beijing_ours=g(f), beijing_anchors=np.array([[q['t'] / 24, (q['t'] + q['L']) / 24] for q in segs if q['a']])); print('field of', name, rep, 'root-mean-square difference: anchors only %.2f, Time-SLAM %.2f' % tuple(np.sqrt(np.mean((g(v) - g(true)) ** 2)) for v in (anchored, f)))
