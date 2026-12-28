"""Sequential matching + order with the commissioning record and several beginnings. arguments: part, parts, dev or test."""
import sys, time, os
from exp3 import *; from seqrec import *; from seq2 import score_map; from devcases import devcase, devanchors
part, nparts, what = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; fn = f'results_ts/seqrec_{what}_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'a', 'd', 'v')); out = open(fn, 'a'); W = lambda **d: (out.write(json.dumps(d) + '\n'), out.flush())
if what == 'dev':
    for r, a in [j for i, j in enumerate((r, a) for r in range(8) for a in (1, .02)) if i % nparts == part]:
        segs0, T, N, h0, hy, Z, P = devcase(r); per = hy['per_day']; segs = devanchors(segs0, r, 1e-9 if a == 1 else a); FO = {c: prepare(segs, N, per, h0, P, c) for c in (False, True)}
        for c in (False, True):
            for m, nf in ((3, 1), (8, 1), (12, 1), (24, 1), (8, 3), (12, 3)): st, v = sequence(segs, T, N, per, h0, FO[c], mino_h=m, neff=nf); W(net='dev', rep=r, a=a, d=0, v=f'{int(c)}_{m}_{nf}', acc=metrics(segs, st, per)['acc'], own=v)
        print(r, a, flush=True)
else:
    B = json.load(open('results_ts/seqrec_tuned.json'))
    for a, d, r, n in [j for i, j in enumerate([(a, d, r, n) for a, d in ((1, 0), (1, 1), (.02, 0), (.01, 0), (.05, 0), (.10, 0)) for r in range(8) for n in ORDER]) if i % nparts == part]:
        if tuple(json.dumps(x) for x in (n, r, a, d, 'several')) in done: continue
        segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; t = time.time()
        if d: k = int(np.random.default_rng(90000 + seed_of(n, r)).permutation(len(segs0))[0]); q = [i for i in np.random.default_rng(95000 + seed_of(n, r)).permutation(len(segs0)) if i != k][d - 1]; segs = [dict(u, a=i == q) for i, u in enumerate(segs0)]
        else: segs = anchors(segs0, seed_of(n, r), a)
        R = several(segs, T, N, per, h0, P, **B); pb = Problem(segs, T, N, h0, hy); E = [float(score_map(pb, s)) for s, _ in R]; A = [metrics(segs, s, per)['acc'] for s, _ in R]; o = [float(v) for _, v in R]; W(net=n, rep=r, a=a, d=d, v='several', accs=[round(x, 4) for x in A], own=[round(x) for x in o], E=[round(x) for x in E], first=A[0], acc=A[int(np.argmax(o))], accE=A[int(np.argmax(E))], sec=round(time.time() - t, 1)); print(a, d, n, r, 'first %.3f own %.3f E %.3f best %.3f' % (A[0], A[int(np.argmax(o))], A[int(np.argmax(E))], max(A)), round(time.time() - t, 1), flush=True)
print('ALL DONE', flush=True)
