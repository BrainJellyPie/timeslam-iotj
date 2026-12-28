"""Tables of the article and of the supplement, computed from the result files. Each table is written to tables/<name>.tex (rows only) and printed."""
import os, json, glob, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = HERE + '/results_ts/'; OUT = HERE + '/tables/'; os.makedirs(OUT, exist_ok=True)
NET = ['Freiburg', 'Novi Sad', 'Beijing AQ', 'Brussels', 'Lausanne']; N3 = NET[:3]; LEVELS = [1, .01, .02, .05, .10]        # one anchor, or a share of the segments
nm = lambda n: n.replace(' AQ', ''); mean = lambda v: float(np.mean(v)) if len(v) else np.nan; F = lambda v, d=1: '' if v is None or np.isnan(v) else f'{v:.{d}f}'
S = lambda v, d=1: '' if v is None or np.isnan(v) else (r'$-$' if round(v, d) < 0 else '$+$' if round(v, d) > 0 else '') + f'{abs(v):.{d}f}'
row = lambda first, cells: first + ' & ' + ' & '.join(cells) + r' \\' + '\n'; MID = '\\midrule\n'


def L(pattern): return [json.loads(l) for f in sorted(glob.glob(R + pattern)) for l in open(f)]


def once(rows, *keys):
    """The last row of every combination of the keys."""
    D = {}
    for r in rows: D[tuple(json.dumps(r.get(k)) for k in keys)] = r
    return list(D.values())


def save(name, title, s): open(OUT + name + '.tex', 'w').write(s); print(f'---- {name}: {title}\n{s}')


# ==== accuracy in the main cases: ACC[method][network, period, anchors, choice of the single anchor]
ours = once(L('v4/ours_*.jsonl'), 'net', 'rep', 'a'); ACC = collections.defaultdict(dict); key = lambda r, d=0: (r['net'], r['rep'], r['a'], d)
for r in ours: ACC['T'][key(r)] = 100 * r['acc']; ACC['T3'][key(r)] = 100 * r['acc3']
for r in L('base_classic_*.jsonl') + L('base_gnn_*.jsonl') + L('base_emb_*.jsonl') + [dict(r, m='transync+') for r in L('sync_test_*.jsonl')] + [r for r in L('iter.jsonl') if r['net'] != 'dev']: ACC[r['m']][key(r)] = 100 * r['acc']
for r in once(L('one_*.jsonl'), 'net', 'rep', 'd', 'm'):
    m = 'T' if r['m'] == 'Time-SLAM' else r['m']; ACC[m][r['net'], r['rep'], 1, r['d']] = 100 * r['acc']
    if m == 'T': ACC['T3'][r['net'], r['rep'], 1, r['d']] = 100 * r['acc3']
for r in once(L('seqrec_test_*.jsonl'), 'net', 'rep', 'a', 'd'): ACC['several'][r['net'], r['rep'], r['a'], r['d']] = 100 * r['accE']
for r in L('ordersim.jsonl'): ACC['order'][key(r, r['d'])] = 100 * r['acc']
T = ACC['T']; per_net = lambda D, n, a: mean([v for k, v in D.items() if k[2] == a and k[0] == n]); over = lambda D, a: mean([per_net(D, n, a) for n in NET if any(k[2] == a and k[0] == n for k in D)]); count = lambda D, a: sum(k[2] == a for k in D)
NAME = {'T': 'Time-SLAM', 'greedy+': 'Sequential matching + order', 'several': '\\quad best of eight', 'iter+': '\\quad with repeated replacement', 'mst+': 'Spanning tree + order', 'transync+': 'TranSync + order', 'ncc+': 'Correlation + order', 'ts2vec+': 'TS2Vec + order', 'softclt+': 'SoftCLT + order', 'clim+': 'Daily pattern + order', 'supervised+': 'Contrastive network + order', 'mantis+': 'Mantis + order', 'dtw+': 'DTW + order', 'greedy': 'Sequential matching', 'mst': 'Spanning tree', 'transync': 'TranSync', 'cemp': 'CEMP', 'ts2vec': 'TS2Vec', 'softclt': 'SoftCLT', 'gnnsync': 'GNNSync', 'mantis': 'Mantis', 'ncc': 'Correlation', 'dtw': 'DTW', 'supervised': 'Contrastive network', 'clim': 'Daily pattern', 'order': 'Order and gap distribution only'}

# ==== Table III
rng = np.random.default_rng(1); D8 = {a: np.array([[mean([T[n, r, a, d] - ACC['several'][n, r, a, d] for d in (0, 1) if (n, r, a, d) in T and (n, r, a, d) in ACC['several']]) for r in range(8)] for n in NET]) for a in LEVELS}
CI = {a: np.percentile([np.mean([rng.choice(D8[a][i], 8) for i in rng.integers(0, 5, 5)]) for _ in range(10000)], [2.5, 97.5]) for a in LEVELS}; s = row('Time-SLAM', [F(over(T, a)) for a in [0] + LEVELS]) + MID
for block in (('greedy+', 'several', 'mst+', 'transync+'), ('greedy', 'mst', 'transync')): s += ''.join(row(NAME[m], [''] + [F(over(ACC[m], a)) for a in LEVELS]) for m in block) + MID
s += row('Difference', [''] + [S(over(T, a) - over(ACC['several'], a)) for a in LEVELS]) + row('\\quad 95\\% interval, lower limit', [''] + [S(CI[a][0]) for a in LEVELS]) + row('\\quad 95\\% interval, upper limit', [''] + [S(CI[a][1]) for a in LEVELS]); save('compare', 'Table III', s)
kk = [k for k in T if k[2] != 0]; print('cases with an anchor', len(kk), '| below 80 %: Time-SLAM', sum(T[k] < 80 for k in kk), 'best of eight', sum(ACC['several'][k] < 80 for k in kk), '| difference above zero in', sum(per_net(T, n, a) > per_net(ACC['several'], n, a) for n in NET for a in LEVELS), 'of 25 combinations of a network and an anchor level')
print('order, distribution of the gaps, and limits only, without an anchor: %.1f' % over(ACC['order'], 0)); ALL = [r for r in ours if r['a'] != 0] + [r for r in once(L('one_*.jsonl'), 'net', 'rep', 'd', 'm') if r['m'] == 'Time-SLAM' and r['d'] == 1]; AG = [r for r in ALL if r['agree'] >= .95]; print('first two maps agree in', len(AG), 'of', len(ALL), 'cases, lowest accuracy among them %.1f' % (100 * min(r['acc'] for r in AG)), '\n')

# ==== Table S2
C_ = collections.defaultdict(list)
for f in glob.glob(R + 'v4/place/*.npz'): n, _, a = os.path.basename(f)[:-4].rsplit('_', 2); z = np.load(f); u = ~z['anc'].astype(bool); C_[n, float(a)].append((z['conf'][u].mean(), (np.abs(z['est'] - z['true'])[u] <= 1).mean()))
save('confidence', 'Table S2', ''.join(row((t if i == 0 else '') + ' & ' + l, [F(100 * mean([x[i] for x in C_[n, a]])) for n in NET]) for a, t in ((1., 'One anchor'), (.02, '2\\% anchors')) for i, l in enumerate(('Confidence', 'Accuracy'))))

# ==== Table S4
s = ''
for t, D, lv in (('Time-SLAM', T, [0] + LEVELS), ('Time-SLAM, tolerance 3~h', ACC['T3'], [0] + LEVELS), (NAME['greedy+'], ACC['greedy+'], [None] + LEVELS), (NAME['mst+'], ACC['mst+'], [None] + LEVELS)): s += (MID if s else '') + ''.join(row((t if i == 0 else '') + ' & ' + nm(n), ['' if a is None else F(per_net(D, n, a)) for a in lv]) for i, n in enumerate(NET))
save('accuracy', 'Table S4', s)

# ==== changed conditions
Rb = once(L('v4/rob_*.jsonl'), 'net', 'rep', 'f', 'x') + [dict(r, f='len') for r in once(L('len_*.jsonl'), 'net', 'rep', 'x')]; PAD = once(L('pad_*.jsonl'), 'net', 'rep', 'a', 'm'); Rc = L('base_robust_*.jsonl') + [r for r in once(L('extra_struct_*.jsonl'), 'net', 'rep', 'f', 'x', 'm') if r['m'] != 'Time-SLAM'] + [dict(r, f='pad', x=7) for r in PAD if r['m'] == 'greedy+' and r['a'] == .02]
nmean = lambda rows, nets=NET: 100 * mean([mean([r['acc'] for r in rows if r['net'] == n]) for n in nets if any(r['net'] == n for r in rows)])

# ==== Table S5
fresh = once(L('fresh_*.jsonl'), 'net', 'rep', 'a', 'm') + [dict(r, m='several') for r in once(L('freshsev_*.jsonl'), 'net', 'rep', 'a')]; apart = once(L('apart_*.jsonl'), 'net', 'rep', 'a', 'm'); ends = once(L('ends_*.jsonl'), 'net', 'rep', 'pad', 'm'); s = ''
for m in ('Time-SLAM', 'greedy+', 'several', 'mst+'):
    c = [nmean([r for r in Q if r['m'] == m and r['a'] == a]) for Q in (fresh, apart) for a in (1, .02)] + [nmean([r for r in ends if r['m'] == m and r['pad'] == p]) for p in (0, 7)]
    c += [nmean([r for r in Rb if r['f'] == f]) for f in ('pad1', 'pad')] if m == 'Time-SLAM' else [nmean([r for r in PAD if r['m'] == m and r['a'] == a]) for a in (1, .02)] if m == 'greedy+' else [np.nan] * 2; s += row(NAME.get(m, m), map(F, c))
save('further', 'Table S5', s)

# ==== Table S6
s = ''
for m in NAME: s += row(NAME[m] + f' & {count(ACC[m], .02)}', [F(over(ACC[m], a)) for a in LEVELS] + [F(per_net(ACC[m], n, .02)) for n in NET]) + (MID if m in ('T', 'dtw+', 'clim') else '')
save('all_methods', 'Table S6', s)

# ==== Table S7
O1 = [r for r in ours if r['a'] == 1]; SV = [r for r in L('seqrec_test_*.jsonl') if r['a'] == 1 and r['d'] == 0]; rg = np.random.default_rng(7); seven = [[i for i, t in enumerate(r['tags']) if t.startswith('r')] for r in O1]
def draws(r, k): e, a = np.array(r['ev']), np.array(r['accs']); return np.mean([a[i[np.argmax(e[i])]] for i in (rg.permutation(len(a))[:k] for _ in range(2000))])
pick = lambda r, i: np.array(r['accs'])[i][np.argmax(np.array(r['ev'])[i])]
Q = [('Time-SLAM, 14 candidate maps', mean([mean(r['accs']) for r in O1]), mean([r['acc'] for r in O1]), mean([max(r['accs']) for r in O1]))] + [(f'\\quad {w} of them, drawn at random', np.nan, mean([draws(r, k) for r in O1]), np.nan) for k, w in ((8, 'eight'), (4, 'four'), (2, 'two'))]
Q += [('\\quad the seven of Table~\\ref{tab:rules}', mean([mean(np.array(r['accs'])[i]) for r, i in zip(O1, seven)]), mean([pick(r, i) for r, i in zip(O1, seven)]), mean([max(np.array(r['accs'])[i]) for r, i in zip(O1, seven)])), ('Sequential matching + order, best of eight', mean([mean(r['accs']) for r in SV]), mean([r['accE'] for r in SV]), mean([max(r['accs']) for r in SV]))]
save('candidates', 'Table S7', ''.join(row(q[0], [F(100 * v) for v in q[1:]]) for q in Q))

# ==== Table S8
cp = [r for r in once(L('comp_*.jsonl'), 'net', 'rep', 'v') if r['rep'] < 4]; save('components', 'Table S8', ''.join(row(t, [F(100 * mean([r['acc'] for r in cp if r['v'] == v and r['net'] == n])) for n in NET] + [F(nmean([r for r in cp if r['v'] == v]))]) for v, t in (('full', 'Complete score'), ('independent readings', 'Readings independent in time'), ('certain map', 'Uncertainty of the map ignored'), ('no node response', 'Responses of the nodes left out'), ('normal noise', 'Normal instead of Student-$t$ noise'))))

# ==== Table S9
main = lambda D, n: mean([D[n, r, .02, 0] for r in range(3)]); at = lambda Q, n, f, x, m=None: F(100 * mean([r['acc'] for r in Q if r['net'] == n and r['f'] == f and r['x'] == x and (m is None or r['m'] == m)])); s = row('Main setting & ', [F(main(ACC[m], n)) for n in N3 for m in ('T', 'greedy+', 'mst+')])
for f, t, xs in [('uptime', 'Mean time up (h)', [12, 18, 24, 72]), ('downtime', 'Mean time off (h)', [2, 24, 48]), ('nodes', 'Number of nodes', [2, 4, 8]), ('common', 'Reboots that hit', [(.5, 'half of the nodes'), (1, 'all nodes')]), ('day', 'Nodes up', [(1, 'only in the daytime')]), ('law', 'Distribution of the times', [('lognormal', 'log-normal'), ('mix', 'log-normal, short and long gaps')]), ('noise', 'Added noise', [.25, .5, 1., 2.]), ('drift', 'Sensor drift', [2., 4.]), ('rate', r'Clock rate error (\%)', [(.01, '1'), (.02, '2')]), ('len', 'Length of the record (days)', [3, 7, 14]), ('lag', 'Age of the record (days)', [90, 180])]:
    s += MID
    for i, x in enumerate(xs): x, u = x if isinstance(x, tuple) else (x, f'{x:g}'); s += row((t if i == 0 else '') + f' & {u}', [c for n in N3 for c in (at(Rb, n, f, x), at(Rc, n, f, x, 'greedy+'), at(Rc, n, f, x, 'mst+'))])
save('conditions', 'Table S9', s); PR = {(r['net'], r['rep'], r['f'], r['x']): r['acc'] for r in Rb}; d = np.array([PR[k] - r['acc'] for r in Rc if r['m'] == 'greedy+' for k in [(r['net'], r['rep'], r['f'], r['x'])] if k in PR]); print('changed conditions: cases', len(d), '| Time-SLAM places more', (d > 1e-9).sum(), 'fewer', (d < -1e-9).sum(), '\n')

# ==== Table S10
wr = L('wrong_*.jsonl'); save('wrong', 'Table S10', ''.join(row(t, [F(100 * f([r['acc'] for r in wr if r['a'] == a and r['x'] == x])) for a in (.02, .05) for f in (np.mean, min)]) for x, t in ((0, 'None'), (1, '1~h'), (24, '24~h'))))

# ==== Table S11
noise = lambda Q: [F(nmean([r for r in Q if r['f'] == 'noise' and r['x'] == x], N3)) for x in (.25, .5, 1., 2.)]; save('noisecheck', 'Table S11', row('Time-SLAM', noise(Rb)) + row('\\quad without the noise check', noise(once(L('robust_*.jsonl'), 'net', 'rep', 'f', 'x'))) + row(NAME['greedy+'], noise([r for r in Rc if r['m'] == 'greedy+'])))

# ==== Tables IV and S12: errors in minutes after the real reboots
REAL = [('Time-SLAM', 'Time-SLAM')] + [(m, NAME[m]) for m in ('greedy+', 'several', 'mst+', 'greedy', 'mst')] + [('order only', NAME['order']), ('back to back', 'Packed one after another')]; E = collections.defaultdict(dict); INNER = collections.defaultdict(dict); SRC = ('Lausanne', 'Brussels')
for k in SRC:
    for d in once(L(f'real2_{k}_0_*.jsonl'), 'w', 'd', 'm') + [dict(d, m='several') for d in L('seqrec_real_*.jsonl') if d['src'] == k]:
        E[k, d['m']][d['w'], d['d']] = np.array(d['err']), np.array(d['L'], float); z = np.load(R + f"real2/{k}_0_{d['w']}_{d['d']}.npz"); T_ = int(z['T']); edge = ((z['s'] < 1.5) | (z['s'] + z['L'] > T_ - 2.5))[~z['anc']]; INNER[k, d['m']][d['w'], d['d']] = 100 * np.mean(np.array(d['err'])[~edge] <= 15)       # segments that touch the first or the last step are left out
share = lambda e, t=15: 100 * np.mean(e <= t); case_means = lambda k, m, t=15: {w: mean([share(e, t) for (w_, _), (e, _) in E[k, m].items() if w_ == w]) for w in range(6)}; PD = collections.defaultdict(list)
for d in once(L('real2_Lausanne_7_*.jsonl'), 'w', 'd', 'm'): PD['one', d['m']].append(share(np.array(d['err'])))
for d in once(L('realpad2_*.jsonl') + L('realpad3_*.jsonl'), 'w', 'd', 'm'):
    k, m = d['m'].split(', '); m = {'Time-SLAM': 'Time-SLAM', 'sequential': 'greedy+', 'tree': 'mst+', 'several': 'several'}.get(m)
    if m: PD[k, m].append(100 * d['acc'])
pd_ = lambda k, m, f: F(f(PD[k, m])) if len(PD[k, m]) >= 25 and m not in ('order only', 'back to back') else ''; s, u = '', ''
for m, t in REAL: s += (MID if m in ('greedy', 'order only') else '') + row(t, [F(v) for k in SRC for v in (mean(list(case_means(k, m).values())), min(share(e) for e, _ in E[k, m].values()), mean(list(INNER[k, m].values())))] + [pd_('one', m, np.mean), pd_('two', m, np.mean), pd_('two', m, min)])
save('real', 'Table IV', s); print('common shift of the network, limits uncertain by seven days, of 30:', {f'{m}, {k} anchor(s)': sum(x < 50 for x in v) for (k, m), v in PD.items() if m in ('Time-SLAM', 'greedy+', 'several', 'mst+')}, '\n')
for k in SRC:
    u += MID if u else ''; base = case_means(k, 'Time-SLAM')
    for i, (m, t) in enumerate(REAL): e = np.concatenate([x[0] for x in E[k, m].values()]); h = np.concatenate([x[1] for x in E[k, m].values()]) / 6; q = case_means(k, m); u += row((k if i == 0 else '') + f' & {t}', [F(mean(list(case_means(k, m, x).values()))) for x in (10, 15, 60)] + [F(mean([100 * l[e_ <= 15].sum() / l.sum() for e_, l in E[k, m].values()]))] + [F(share(e[(h >= a) & (h < b)])) for a, b in ((0, 3), (3, 12), (12, 48), (48, 1e9))] + ['' if m == 'Time-SLAM' else str(sum(q[w] < base[w] for w in q))])
save('realsup', 'Table S12', u)

# ==== Table S13
AR = {r['m']: r for r in L('real3s_0_*.jsonl') if r['d'] == 0}; s = ''
for m, t in REAL:
    if m in ('several', 'mst'): continue
    e, l = np.array(AR[m]['err']), np.array(AR[m]['L']); s += row(t, [F(share(e, x)) for x in (30, 60, 180)] + [F(100 * l[e <= 60].sum() / l.sum())])
save('archive', 'Table S13', s)

# ==== Table S14
st = once(L('station_*.jsonl'), 'net', 'rep', 'pad', 'm') + once(L('stationts_*.jsonl'), 'net', 'rep', 'pad') + [dict(r, pad=p, m='Time-SLAM') for Q, p in ((O1, 0), ([r for r in Rb if r['f'] == 'pad1'], 7)) for r in Q if r['net'] in ('Freiburg', 'Brussels', 'Lausanne')]; V = {n: [100 * mean([r['acc'] for r in st if r['net'] == n and r['pad'] == p and r['m'] == m]) for p in (0, 7) for m in ('Time-SLAM', 'station only', 'Time-SLAM + station')] for n in NET}
save('station', 'Table S14', ''.join(row(nm(n), map(F, V[n])) for n in NET) + MID + row('Mean', map(F, np.mean([V[n] for n in NET], 0))))

# ==== Table S15
FE = L('v4/field.jsonl'); VAR = {'Freiburg': ['Temperature', 'Humidity'], 'Novi Sad': ['Temperature'], 'Beijing AQ': [r'PM$_{2.5}$', r'NO$_2$', 'CO', r'O$_3$'], 'Brussels': ['Temperature', 'Humidity'], 'Lausanne': ['Temperature', 'Humidity']}
save('field', 'Table S15', ''.join(row((nm(n) if i == 0 else '') + f' & {v}', [F(mean([r[m][i] for r in FE if r['net'] == n and r['a'] == a]), 3) for a in (1, .02) for m in ('Time-SLAM', 'DDTS + order', 'anchors only')]) for n in NET for i, v in enumerate(VAR[n])))
