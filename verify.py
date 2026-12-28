"""Check of the result files: the accuracy of every case of Time-SLAM is computed again from its placements, and the anchors and the order of the segments are tested. Placed starts are chosen one by one, hence rare overlaps are possible (supplement, Section S-III)."""
import json, glob, numpy as np
from exp import ORDER, REPS
def constraints(node, s, L):
    pairs = order = over = 0
    for k in np.unique(node): i = np.where(node == k)[0]; a, b = s[i], L[i]; pairs += len(i) - 1; order += int((a[1:] <= a[:-1]).sum()); over += int((a[1:] < a[:-1] + b[:-1]).sum())
    return np.array([pairs, order, over])
O = {(r['net'], r['rep'], r['a']): r for f in sorted(glob.glob('results_ts/v4/ours_*.jsonl')) for r in map(json.loads, open(f))}; worst = moved = nest = 0; c = np.zeros(3, int)
for (n, r, a), d in O.items():
    z = np.load(f'results_ts/v4/place/{n}_{r}_{a}.npz'); fr = ~z['anc'].astype(bool); worst = max(worst, abs((np.abs(z['est'] - z['true'])[fr] <= 1).mean() - d['acc'])); moved += int((z['est'][~fr] != z['true'][~fr]).sum()); c += constraints(z['node'], z['est'], z['L'])
print('simulated reboots: cases', len(O), '| largest difference between the stored and the recomputed accuracy', worst, '| moved anchors', moved, '| pairs of neighboring segments %d, in the wrong order %d, overlapping %d' % tuple(c))
for n in ORDER:                                                       # the anchors of a lower level are contained in those of a higher level
    for r in range(REPS): A = [set(np.where(np.load(f'results_ts/v4/place/{n}_{r}_{a}.npz')['anc'])[0]) for a in (1, .01, .02, .05, .1) if (n, r, a) in O]; nest += sum(not x <= y for x, y in zip(A[:-1], A[1:]))
print('anchor levels that are not nested', nest); worst = k = 0; c = np.zeros(3, int)
for f in sorted(glob.glob('results_ts/real2_*.jsonl')):
    src, pad = f.split('/')[-1].split('_')[1:3]
    for d in map(json.loads, open(f)):
        if d['m'] == 'Time-SLAM': z = np.load(f"results_ts/real2/{src}_{pad}_{d['w']}_{d['d']}.npz"); fr = ~z['anc'].astype(bool); worst = max(worst, np.abs(np.abs(z['est'] - z['s'])[fr] * 10 - np.array(d['err'])).max()); k += 1; c += constraints(z['node'], z['est'], z['L'])
print('real reboots: cases', k, '| largest difference between the stored and the recomputed errors in minutes %.3f' % worst, '| pairs of neighboring segments %d, in the wrong order %d, overlapping %d' % tuple(c))
