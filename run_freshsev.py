"""Sequential matching with the order and several beginnings on the 20 further cases."""
import sys, time, os
from exp3 import *; from run_fresh import fresh; from seqrec import several; from seq2 import score_map
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/freshsev_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'a')); out = open(fn, 'a'); BS = json.load(open('results_ts/seqrec_tuned.json'))
for a, r, n in [j for i, j in enumerate((a, r, n) for a in (1, .02) for r in range(4) for n in ORDER) if i % nparts == part]:
    if tuple(json.dumps(x) for x in (n, r, a)) in done: continue
    segs0, T, N, h0, hy, Z, P = fresh(n, r); per = hy['per_day']; segs = anchors(segs0, 50000 + seed_of(n, r), a); R = several(segs, T, N, per, h0, P, **BS); pb = Problem(segs, T, N, h0, hy); x = R[int(np.argmax([float(score_map(pb, s)) for s, _ in R]))][0]
    d = dict(net=n, rep=r, a=a, m='several', **metrics(segs, x, per)); out.write(json.dumps(d) + '\n'); out.flush(); print(a, n, r, round(d['acc'], 3), flush=True)
print('ALL DONE', flush=True)
