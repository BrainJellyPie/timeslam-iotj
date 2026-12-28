"""Order and gap distribution only, without any reading, on all test cases with simulated reboots and all anchor levels."""
from exp3 import *; import baselines as B_
out = open('results_ts/ordersim.jsonl', 'w')
for r in range(8):
    for n in ORDER:
        segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']
        for a, d in ((0, 0), (1, 0), (1, 1), (.01, 0), (.02, 0), (.05, 0), (.10, 0)):
            if d: k = int(np.random.default_rng(90000 + seed_of(n, r)).permutation(len(segs0))[0]); q = [i for i in np.random.default_rng(95000 + seed_of(n, r)).permutation(len(segs0)) if i != k][d - 1]; segs = [dict(u, a=i == q) for i, u in enumerate(segs0)]
            else: segs = anchors(segs0, seed_of(n, r), a)
            x = B_.chain_scores(Problem(segs, T, N, h0, hy), [np.zeros(T) for _ in segs], True); out.write(json.dumps(dict(net=n, rep=r, a=a, d=d, m='order only', **metrics(segs, x, per))) + '\n'); out.flush()
print('ALL DONE')
