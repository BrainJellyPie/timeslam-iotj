"""One component of the score taken away at a time, complete method, 2 % anchors, first four test periods."""
import sys, time, os
from exp3 import *; from core import fit_hyper
class NoUncertainty(Problem):
    def view(self, mu, P, V, hn): return super().view(mu, P * 0, V * 0, hn)
part, nparts = int(sys.argv[1]), int(sys.argv[2]); fn = f'results_ts/comp_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'a', 'v')); out = open(fn, 'a')
for a, v, r, n in [j for i, j in enumerate((a, v, r, n) for a in (.02,) for v in ('full', 'independent readings', 'certain map', 'no node response', 'normal noise') for r in range(4) for n in ORDER) if (i // 2) % nparts == part]:
    if tuple(json.dumps(x) for x in (n, r, a, v)) in done: continue
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; segs = anchors(segs0, seed_of(n, r), a)
    if v in ('independent readings', 'normal noise'): hy = fit_hyper(P, (h0 - P.shape[0]) % per, per, colored=v != 'independent readings', student=v != 'normal noise'); hy = checked((segs, T, N, h0, hy, Z, P))[4]
    pb = (NoUncertainty if v == 'certain map' else Problem)(segs, T, N, h0, hy); t = time.time(); x = timeslam(pb, **(dict(node_resp=False) if v == 'no node response' else {}))
    d = dict(net=n, rep=r, a=a, v=v, agree=x['agree'], sec=round(time.time() - t, 1), **metrics(segs, x['starts'], per)); out.write(json.dumps(d) + '\n'); out.flush(); print(v, n, r, round(d['acc'], 3), d['sec'], flush=True)
print('ALL DONE', flush=True)
