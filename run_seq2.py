"""Final placements: one map or several candidate maps, with and without the order of the segments. Every anchor level."""
import sys, time, os
from exp3 import *; from seq2 import *
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/seq2_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'a', 'v')); out = open(fn, 'a')
jobs = [(v, n, r, a) for v, a in (('many', 1), ('one', 1), ('many', .02), ('one', .02), ('one', .01), ('one', .05), ('one', .10)) for r in range(8) for n in ORDER]
for v, n, r, a in [j for i, j in enumerate(jobs) if i % nparts == part]:
    if tuple(json.dumps(x) for x in (n, r, a, v)) in done: continue
    segs0, T, N, h0, hy, Z, P = case(n, r); segs = anchors(segs0, seed_of(n, r), a); pb = Problem(segs, T, N, h0, hy); t = time.time(); per = hy['per_day']
    if v == 'many': S, e = final_maps(pb); s = S[int(np.argmax(e))]; k = dict(accs=[round(metrics(segs, x, per)['acc'], 3) for x in S], ev=[round(float(x), 1) for x in e])
    else: s = solve_fix(pb, grow=.02, keep_post=False, order=v != 'no order', **HF[3])['starts']; k = {}
    out.write(json.dumps(dict(net=n, rep=r, a=a, v=v, sec=round(time.time() - t, 1), **k, **metrics(segs, s, per))) + '\n'); out.flush(); print(v, n, r, a, round(metrics(segs, s, per)['acc'], 3), round(time.time() - t), 's', k.get('accs', ''), flush=True)
print('ALL DONE', flush=True)
