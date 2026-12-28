"""Real reboots with limits uncertain by seven days: sequential matching + order with several beginnings (one and two anchors), spanning tree + order (two anchors)."""
import sys, time, os, json
from real2 import *; from seqrec import several; from seq2 import score_map; import baselines as B_
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/realpad3_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('w', 'd', 'm')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a'); G = json.load(open('results_ts/tuned.json')); BS = json.load(open('results_ts/seqrec_tuned.json'))
for w in range(6):
    if w % nparts != part: continue
    segs0, T, N, h0, hy, P, allb = problem(w, 'Lausanne', 7); pr = None
    for d in range(5):
        segs = draw(segs0, w, d); one = [i for i, q in enumerate(segs) if q['a']][0]; p = [int(i) for i in np.random.default_rng(97000 + w + 1000 * d).permutation(len(segs)) if i != one][0]; two = [dict(q, a=i in (one, p)) for i, q in enumerate(segs)]
        def sev(sg): R = several(sg, T, N, PER, h0, P, **BS); pb = Problem(sg, T, N, h0, hy); return R[int(np.argmax([float(score_map(pb, s)) for s, _ in R]))][0]
        for m, sg, f in (('two, tree', two, lambda: B_.mst(two, T, N, *B_.pairs(segs0, PER, **G['mst+']), True)), ('one, several', segs, lambda: sev(segs)), ('two, several', two, lambda: sev(two))):
            if (w, d, m) in done: continue
            t = time.time(); e = err(sg, f()); out.write(json.dumps(dict(w=w, d=d, m=m, acc=float(np.mean(e <= 15)), acc1=float(np.mean(e <= 60)))) + '\n'); out.flush(); print(w, d, m, round(float(np.mean(e <= 15)), 3), round(time.time() - t), flush=True)
print('ALL DONE', flush=True)
