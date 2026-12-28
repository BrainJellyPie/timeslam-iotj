"""Accuracy of the two strongest comparison methods recomputed from the saved placements and the true starts."""
import json, glob, numpy as np
from exp import *
n = moved = 0; mx = 0
for f in glob.glob('results_ts/base_classic_*.jsonl'):
    for r in map(json.loads, open(f)):
        if r['m'] not in ('greedy+', 'mst+') or not r['a']: continue
        s0, T, N, h0, hy, Z, P = case(r['net'], r['rep']); s = anchors(s0, 100 * ORDER.index(r['net']) + r['rep'], r['a']); x = np.load(f"results_ts/place_base/{r['m']}_{r['net']}_{r['rep']}_{r['a']}.npz")['est']; t = np.array([q['t'] for q in s]); an = np.array([q['a'] for q in s])
        mx = max(mx, abs((np.abs(x - t)[~an] <= hy['per_day'] / 24).mean() - r['acc'])); moved += int((x[an] != t[an]).sum()); n += 1
print('placements', n, '| largest difference between saved and recomputed accuracy', mx, '| moved anchors', moved)
