"""Setting of the greedy placement on learned embeddings, on the development cases only."""
import os, json, pickle, time
from devcases import *; import baselines as B
out = open('results_ts/tune_emb.jsonl', 'w')
for m in ('ts2vec', 'softclt', 'mantis', 'supervised'):
    for c in range(len(CASES)):
        f = f'.cache/emb/{m}/dev_{c}.pkl'
        if not os.path.exists(f): print('missing', f); continue
        E = pickle.load(open(f, 'rb')); segs0, T, N, h0, hy, Z, P = devcase(c); per = hy['per_day']
        for a in (.02, .10):
            segs = devanchors(segs0, c, a)
            for o in (False, True):
                for g in (None, 'node', 'boot'): t = time.time(); x = B.greedy(segs, T, N, per, o, E, mino_h=8., centre=g); out.write(json.dumps(dict(case=c, net=CASES[c][0], a=a, m=m + ('+' if o else ''), g=dict(mino_h=8., centre=g), sec=round(time.time() - t, 2), **metrics(segs, x, per))) + '\n'); out.flush()
    print(m, 'done', flush=True)
