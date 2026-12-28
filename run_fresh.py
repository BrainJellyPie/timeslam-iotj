"""The method as fixed, on cases that were not used before: new reboots everywhere, in Beijing the weeks between the test periods, in Brussels and Lausanne stations that were not drawn for the test period, in Freiburg and Novi Sad periods shifted by half a step (Freiburg with new stations drawn)."""
import sys, time, os
from exp3 import *; import exp, baselines as B_
from noise_check import adapt
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/fresh_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'a', 'm')); out = open(fn, 'a'); G = json.load(open('results_ts/tuned.json'))


def fresh(name, rep):
    if exp.NETS is None: exp.case(name, 0)
    k, d0, st, w, pv, N, v, th = CFG[name]; net = exp.NETS[k]; per = net['per_day'] // th; q = 2 * rep; off = {'Freiburg': st / 2, 'Novi Sad': st / 2, 'Beijing AQ': 45, 'Brussels': 0, 'Lausanne': 0}[name]; days = 40 if name == 'Beijing AQ' else w; t0 = int((d0 + int(q * st) + off) * per); T, pT = int(days * per), int(pv * per); X = net['X'][::th]; X = X if v is None else X[..., v]
    ok = [n for n in range(X.shape[1]) if np.isfinite(X[t0:t0 + T, n]).any(-1).mean() > .85 and np.isfinite(X[t0 - pT:t0, n]).any(-1).mean() > .5]
    if name in ('Brussels', 'Lausanne'): used = set(np.random.default_rng(7000 + q).permutation(ok)[:N].tolist()); ok = [n for n in ok if n not in used]
    nodes = np.random.default_rng(17000 + rep).permutation(ok)[:N]; return checked(build(net, t0, days, pv, 17000 + rep, var=v, nodes=nodes, thin=th))


if __name__ == '__main__':
    for a, r, n in [j for i, j in enumerate((a, r, n) for a in (1, .02) for r in range(4) for n in ORDER) if i % nparts == part]:
        segs0, T, N, h0, hy, Z, P = fresh(n, r); per = hy['per_day']; segs = anchors(segs0, 50000 + seed_of(n, r), a); pb = Problem(segs, T, N, h0, hy)
        for m, f in {'greedy+': lambda: B_.greedy(segs, T, N, per, True, **G['greedy+']), 'mst+': lambda: B_.mst(segs, T, N, *B_.pairs(segs0, per, **G['mst+']), True), 'Time-SLAM': lambda: timeslam(pb)}.items():
            if tuple(json.dumps(x) for x in (n, r, a, m)) in done: continue
            t = time.time(); x = f(); k = {}
            if m == 'Time-SLAM': k = dict(agree=x['agree'], moved=x['moved'], tag=x['tags'][x['pick']], ev=[round(float(e), 1) for e in x['evidences']], tags=x['tags'], accs=[round(metrics(segs, s, per)['acc'], 4) for s in x['all_starts']]); x = x['starts']
            d = dict(net=n, rep=r, a=a, m=m, N=N, K=len(segs), sec=round(time.time() - t, 1), **k, acc3=metrics(segs, x, per, 3.)['acc'], **metrics(segs, x, per)); out.write(json.dumps(d) + '\n'); out.flush(); print(a, n, r, m, N, len(segs), round(d['acc'], 3), d['sec'], flush=True)
    print('ALL DONE', flush=True)
