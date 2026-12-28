"""Best development setting of every comparison method -> results_ts/tuned.json"""
import json, glob, collections, numpy as np
R = [json.loads(l) for f in ['results_ts/tune_0.jsonl', 'results_ts/tune_1.jsonl', 'results_ts/tune_2.jsonl', *sorted(glob.glob('results_ts/tune_3_*.jsonl')), *glob.glob('results_ts/tune_emb.jsonl')] for l in open(f)]; D = collections.defaultdict(lambda: collections.defaultdict(list)); NET = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R: k = json.dumps(r['g']); D[r['m']][k].append(r['acc']); NET[(r['m'], k)][(r['net'], r['a'])].append(r['acc'])
out = {}
for m, d in D.items():
    s = sorted(((np.mean(v), len(v), k) for k, v in d.items()), reverse=True); out[m] = json.loads(s[0][2]); print(f'{m:12s} best {s[0][0]:.3f} worst {s[-1][0]:.3f} n {s[0][1]}  {s[0][2]}   ' + ' '.join(f'{n[:4]}{a:g} {np.mean(v):.2f}' for (n, a), v in sorted(NET[(m, s[0][2])].items())))
json.dump(out, open('results_ts/tuned.json', 'w'), indent=1)
