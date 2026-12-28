"""Main cases of Time-SLAM: five networks, eight test periods, six anchor levels. One JSON line per case; the placements, confidences and fields are kept in results_ts/v4/place. arguments: part, parts."""
import sys, time, os
import exp; from exp3 import *
part, nparts = int(sys.argv[1]), int(sys.argv[2]); os.makedirs('results_ts/v4/place', exist_ok=True); fn = f'results_ts/v4/ours_{part}.jsonl'; done = todo(fn, ('net', 'rep', 'a')); out = open(fn, 'a'); BETA = {}
for a, r, n in [j for i, j in enumerate((a, r, n) for a in (1, .02, .01, .05, .10, 0) for r in range(REPS) for n in ORDER) if i % nparts == part]:
    if tuple(json.dumps(x) for x in (n, r, a)) in done: continue
    if (n, r) not in BETA: z = exp.case(n, r); BETA[n, r] = commission_temperature(z[6], (z[3] - z[6].shape[0]) % z[4]['per_day'], z[4])[0]      # exponent of the likelihood, from the commissioning record alone
    segs0, T, N, h0, hy, Z, P = case(n, r); per = hy['per_day']; beta = BETA[n, r]; segs = anchors(segs0, seed_of(n, r), a); fr = [i for i, q in enumerate(segs) if not q['a']]; t = time.time(); x = timeslam(Problem(segs, T, N, h0, hy), temper=beta)
    d = dict(net=n, rep=r, a=a, m='Time-SLAM', K=len(segs), na=len(segs) - len(fr), beta=beta, excess=float(hy['excess'].max()), sec=round(time.time() - t, 1), conf=float(x['conf'][fr].mean()), pick=x['pick'], tags=x['tags'], ev=[round(float(v), 1) for v in x['evidences']], accs=[round(metrics(segs, s, per)['acc'], 4) for s in x['all_starts']], agree=x['agree'], moved=x['moved'], acc3=metrics(segs, x['starts'], per, 3.)['acc'], **metrics(segs, x['starts'], per))
    np.savez_compressed(f'results_ts/v4/place/{n}_{r}_{a}.npz', true=[q['t'] for q in segs], est=x['starts'], conf=x['conf'], L=[q['L'] for q in segs], node=[q['n'] for q in segs], anc=[q['a'] for q in segs], field=x['field'].astype('f4'), var=x['var'].astype('f4'), beta=beta, raw_est=x['all_starts'][x['pick']]); out.write(json.dumps(d) + '\n'); out.flush(); print(a, n, r, 'acc %.3f conf %.3f' % (d['acc'], d['conf']), 'agree %.2f' % d['agree'], x['tags'][x['pick']], d['sec'], 's', flush=True)
print('ALL DONE', flush=True)
