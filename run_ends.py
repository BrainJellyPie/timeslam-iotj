"""The last segment of every node is dated, as when the data are read out at the end of a deployment. Exact limits, and a first date that is uncertain by seven days on either side."""
import sys, time, os
from exp3 import *; from seqrec import several; from seq2 import score_map; import baselines as B_
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/ends_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'pad', 'm')); out = open(fn, 'a'); G = json.load(open('results_ts/tuned.json')); BS = json.load(open('results_ts/seqrec_tuned.json'))
for pad, r, n in [j for i, j in enumerate((p, r, n) for p in (0, 7) for r in range(8) for n in ORDER) if i % nparts == part]:
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; last = {}
    for i, q in enumerate(segs0):
        if q['n'] not in last or segs0[last[q['n']]]['k'] < q['k']: last[q['n']] = i
    S = set(last.values()); segs = [dict(q, a=i in S, t=q['t'] + pad * per) for i, q in enumerate(segs0)]; T2 = T + pad * per
    def sev():
        R = several(segs, T2, N, per, h0, P, **BS); pb = Problem(segs, T2, N, h0, hy); return R[int(np.argmax([float(score_map(pb, s)) for s, _ in R]))][0]
    for m, f in {'Time-SLAM': lambda: timeslam(Problem(segs, T2, N, h0, hy)), 'several': sev, 'greedy+': lambda: B_.greedy(segs, T2, N, per, True, **G['greedy+']), 'mst+': lambda: B_.mst(segs, T2, N, *B_.pairs(segs0, per, **G['mst+']), True)}.items():
        if tuple(json.dumps(x) for x in (n, r, pad, m)) in done: continue
        t = time.time(); x = f(); k = {}
        if m == 'Time-SLAM': k = dict(agree=x['agree'], moved=x['moved']); x = x['starts']
        d = dict(net=n, rep=r, pad=pad, m=m, na=len(S), K=len(segs), sec=round(time.time() - t, 1), **k, **metrics(segs, x, per)); out.write(json.dumps(d) + '\n'); out.flush(); print(pad, n, r, m, len(S), round(d['acc'], 3), d['sec'], flush=True)
print('ALL DONE', flush=True)
