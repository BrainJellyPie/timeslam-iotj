"""Development cases: accuracy with and without the maps whose placements are final while they grow."""
import sys, time, os
from exp3 import *; from ts4 import *; from devcases import devcase, devanchors
part, nparts = int(sys.argv[1]), int(sys.argv[2]); os.makedirs('results_ts/v4', exist_ok=True); fn = f'results_ts/v4/dev_{part}.jsonl'; done = todo(fn, ('rep', 'a')); out = open(fn, 'a')
for a, r in [j for i, j in enumerate((a, r) for a in (1, .02) for r in range(8)) if i % nparts == part]:
    if (json.dumps(r), json.dumps(a)) in done: continue
    segs0, T, N, h0, hy, Z, P = devcase(r); segs = devanchors(segs0, r, 1e-9 if a == 1 else a); per = hy['per_day']; t = time.time(); x = timeslam4(Problem(segs, T, N, h0, hy)); ev = np.array(x['evidences']); ac = [round(metrics(segs, s, per)['acc'], 4) for s in x['all_starts']]; w = [i for i, g in enumerate(x['tags']) if 'c' not in g]; b0 = w[int(np.argmax(ev[w]))]
    d = dict(rep=r, a=a, agree=x['agree'], tags=x['tags'], ev=ev.round(1).tolist(), accs=ac, acc=ac[x['pick']], without=ac[b0], sec=round(time.time() - t, 1)); out.write(json.dumps(d) + '\n'); out.flush(); print(a, r, 'without %.3f' % d['without'], 'with %.3f' % d['acc'], x['tags'][x['pick']], round(x['agree'], 2), d['sec'], flush=True)
print('ALL DONE', flush=True)
