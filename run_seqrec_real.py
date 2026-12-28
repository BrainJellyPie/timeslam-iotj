"""Sequential matching + order with several beginnings on the real reboots."""
import sys, time, os, json
from real2 import *; from seqrec import *; from seq2 import score_map
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/seqrec_real_{part}.jsonl'; done = {tuple(json.loads(l)[k] for k in ('src', 'w', 'd')) for l in open(fn)} if os.path.exists(fn) else set(); out = open(fn, 'a'); B = json.load(open('results_ts/seqrec_tuned.json'))
for src, w in [j for i, j in enumerate((s, w) for w in range(6) for s in ('Lausanne', 'Brussels')) if i % nparts == part]:
    segs0, T, N, h0, hy, P, allb = problem(w, src, 0)
    for d in range(5):
        if (src, w, d) in done: continue
        segs = draw(segs0, w, d); t = time.time(); R = several(segs, T, N, PER, h0, P, **B); pb = Problem(segs, T, N, h0, hy); E = [float(score_map(pb, s)) for s, _ in R]; A = [err(segs, s) for s, _ in R]; b = int(np.argmax(E)); o = int(np.argmax([v for _, v in R])); q = dict(src=src, w=w, d=d, m='several', err=np.round(A[b], 2).tolist(), own=float(np.mean(A[o] <= 15)), accs=[round(float(np.mean(a <= 15)), 3) for a in A], E=[round(e) for e in E], L=[u['L'] for u in segs if not u['a']], sec=round(time.time() - t, 1)); out.write(json.dumps(q) + '\n'); out.flush(); print(src, w, d, 'first %.3f' % q['accs'][0], 'E %.3f' % q['accs'][b], 'own %.3f' % q['own'], 'best %.3f' % max(q['accs']), q['sec'], flush=True)
print('ALL DONE', flush=True)
