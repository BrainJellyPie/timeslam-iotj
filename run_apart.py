"""The method as fixed, on test periods that overlap neither a development period nor a test period: 2016 for Novi Sad, 2013 and 2014 for Beijing. New reboots and anchors."""
import sys, time, os
from exp3 import *; import exp, baselines as B_
from seqrec import several; from seq2 import score_map
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/apart_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'a', 'm')); out = open(fn, 'a'); G = json.load(open('results_ts/tuned.json')); BS = json.load(open('results_ts/seqrec_tuned.json'))
DAY = {'Novi Sad': (90, 187, 297, 343), 'Beijing AQ': (150, 340, 560, 650)}; DEV = {'Novi Sad': (40, 140, 250), 'Beijing AQ': (60, 250, 450)}


def apart(name, rep):
    if exp.NETS is None: exp.case(name, 0)
    k, d0, st, w, pv, N, v, th = CFG[name]; d = DAY[name][rep]; assert all(d >= x + w or d + w <= x for x in DEV[name]) and d + w <= d0
    return checked(build(exp.NETS[k], d * 24, w, pv, 27000 + 10 * ORDER.index(name) + rep, N, var=v, thin=th))


if __name__ == '__main__':
    for a, r, n in [j for i, j in enumerate((a, r, n) for a in (1, .02) for r in range(4) for n in DAY) if (i // 2 + i) % nparts == part]:
        segs0, T, N, h0, hy, Z, P = apart(n, r); per = hy['per_day']; segs = anchors(segs0, 60000 + seed_of(n, r), a); pb = Problem(segs, T, N, h0, hy)
        def sev(): R = several(segs, T, N, per, h0, P, **BS); return R[int(np.argmax([float(score_map(pb, s)) for s, _ in R]))][0]
        for m, f in {'Time-SLAM': lambda: timeslam(pb), 'greedy+': lambda: B_.greedy(segs, T, N, per, True, **G['greedy+']), 'several': sev, 'mst+': lambda: B_.mst(segs, T, N, *B_.pairs(segs0, per, **G['mst+']), True)}.items():
            if tuple(json.dumps(x) for x in (n, r, a, m)) in done: continue
            t = time.time(); x = f(); k = {}
            if m == 'Time-SLAM': k = dict(agree=x['agree'], moved=x['moved'], tag=x['tags'][x['pick']], accs=[round(metrics(segs, s, per)['acc'], 4) for s in x['all_starts']]); x = x['starts']
            d = dict(net=n, rep=r, a=a, m=m, N=N, K=len(segs), sec=round(time.time() - t, 1), **k, acc3=metrics(segs, x, per, 3.)['acc'], **metrics(segs, x, per)); out.write(json.dumps(d) + '\n'); out.flush(); print(a, n, r, m, N, len(segs), round(d['acc'], 3), d['sec'], flush=True)
    print('ALL DONE', flush=True)
