"""Comparison methods on the test cases of run_main4.py: same boots, anchors and commissioning record. Settings come from the development cases (tuned.json)."""
import sys, json, time, os, pickle, numpy as np
from exp import *; import baselines as B
part, nparts, what = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; fn = f'results_ts/base_{what}_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('net', 'rep', 'a', 'm')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a'); G = json.load(open('results_ts/tuned.json')); os.makedirs('results_ts/place_base', exist_ok=True)
if what == 'gnn': from gnnsync import gnnsync
LV = [.02, 1, .01, .05, .10]; EM = ('ts2vec', 'softclt', 'mantis', 'supervised'); jobs = [(r, n) for r in range(REPS) for n in ORDER]; sp = lambda g: ({k: v for k, v in g.items() if k in ('q', 'kn')}, {k: v for k, v in g.items() if k in ('mino_h', 'neff')})
for r, n in [j for i, j in enumerate(jobs) if i % nparts == part]:
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; PR = {}
    def pr(g):
        k = tuple(sorted(g.items()))
        if k not in PR: PR[k] = B.pairs(segs0, per, **g)
        return PR[k]
    if what == 'emb': E = {m: pickle.load(open(f'.cache/emb/{m}/{n}_{r}.pkl', 'rb')) for m in EM if os.path.exists(f'.cache/emb/{m}/{n}_{r}.pkl')}
    for a in ([0] if what == 'classic' else []) + LV:
        segs = anchors(segs0, 100 * ORDER.index(n) + r, a); pb = Problem(segs, T, N, h0, hy); M = {}
        if what == 'classic':
            for o in (False, True):
                p = '+' * o; fs = ('clim',) if a == 0 else ('clim', 'ncc', 'dtw')
                for f in fs: M[f + p] = lambda f=f, o=o, p=p: getattr(B, f)(pb, o, **G[f + p])
                if a: M['greedy' + p] = lambda o=o, p=p: B.greedy(segs, T, N, per, o, **G['greedy' + p]); M['mst' + p] = lambda o=o, p=p: B.mst(segs, T, N, *pr(G['mst' + p]), o)
            if a:
                for f in ('transync', 'cemp'): M[f] = lambda f=f: getattr(B, f)(segs, T, *pr(sp(G[f])[1]), per, **sp(G[f])[0])
        if what == 'gnn': M['gnnsync'] = lambda: gnnsync(segs, T, *pr(sp(G['gnnsync'])[1]), per, **sp(G['gnnsync'])[0])
        if what == 'emb':
            for m in E:
                for o in (False, True): M[m + '+' * o] = lambda m=m, o=o: B.greedy(segs, T, N, per, o, E[m], **G[m + '+' * o])
        for m, f in M.items():
            if (n, r, a, m) in done: continue
            t = time.time(); x = np.asarray(f()); sec = time.time() - t; d = dict(net=n, rep=r, a=a, m=m, K=len(segs), na=sum(q['a'] for q in segs), sec=round(sec, 2), **metrics(segs, x, per)); d['acc3'] = metrics(segs, x, per, 3.)['acc']; out.write(json.dumps(d) + '\n'); out.flush()
            if m in ('greedy+', 'mst+'): np.savez_compressed(f'results_ts/place_base/{m}_{n}_{r}_{a}.npz', est=x)
    print(n, r, time.strftime('%H:%M:%S'), flush=True)
print('ALL DONE', flush=True)
