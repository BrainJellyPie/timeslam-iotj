"""Build one common format for every network: X (time, node, variable) with NaN for missing or gap-filled values.
Freiburg: only values marked 'observed' are kept. Beijing: the twelve sites share copies of the same weather series, therefore only their own
air-quality analysers are used. LUCE and WOW-BE: 10 min means of the raw readings."""
import os, io, zipfile, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache/'); D = C + 'data/'; out = {}
import sys
if len(sys.argv) > 1: out = pickle.load(open(C + 'nets.pkl', 'rb'))

def pack(name, X, idx, per_day, var, ids, note=''):
    X = X.astype('float32'); out[name] = dict(X=X, t=pd.DatetimeIndex(idx), per_day=per_day, var=var, ids=list(ids), note=note)
    print(name, X.shape, var, 'missing %.3f' % np.isnan(X).mean(), idx[0], idx[-1], flush=True)

def first():
    # Freiburg, hourly
    f = pd.read_csv(D + 'frei.csv', skiprows=1, names=['t', 's', 'v', 'x', 'q']); f['t'] = pd.to_datetime(f.t).dt.tz_localize(None); f.loc[f.q != 'observed', 'x'] = np.nan
    hh = pd.date_range(f.t.min(), f.t.max(), freq='h'); st = sorted(f.s.unique())
    P = [f[f.v == v].pivot(index='t', columns='s', values='x').reindex(index=hh, columns=st) for v in ('Ta_deg_C', 'RH_percent')]
    g = P[0].columns[(P[0].isna().mean() < .06) & (P[1].isna().mean() < .06)]; pack('Freiburg', np.stack([p[g].values for p in P], -1), P[0].index, 24, ['T', 'RH'], g)
    # Novi Sad, hourly
    n = pd.read_csv(zipfile.ZipFile(D + 'novi.zip').open('NSUNET_Ta dataset_and_site metadata/NSUNET_Ta_12urban_QC_2016_2017.csv'), sep=None, engine='python')
    idx = pd.date_range('2016-01-01', periods=len(n), freq='h'); assert n.date.iloc[0] == '1.1.2016'
    pack('Novi Sad', n.iloc[:, 2:].apply(pd.to_numeric, errors='coerce').values[..., None], idx, 24, ['T'], n.columns[2:])
    # Beijing air quality, hourly
    zi = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(D + 'bj.zip').open('PRSA2017_Data_20130301-20170228.zip').read())); B = {}
    for x in zi.namelist():
        if x.endswith('.csv'): q = pd.read_csv(zi.open(x)); q.index = pd.to_datetime(q[['year', 'month', 'day', 'hour']]); B[q.station.iloc[0]] = q
    V = ['PM2.5', 'NO2', 'CO', 'O3']; X = np.stack([np.stack([B[k][v].values for k in B], 1) for v in V], -1).astype(float)
    for c, v in enumerate(V): X[..., c] = np.log(np.maximum(X[..., c], {'PM2.5': 3, 'NO2': 2, 'CO': 100, 'O3': 2}[v])) if v != 'O3' else np.sqrt(np.maximum(X[..., c], 0))
    pack('Beijing AQ', X, B[list(B)[0]].index, 24, ['PM2.5', 'NO2', 'CO', 'O3'], B)

    # LUCE, 10 min
    S = pickle.load(open(C + 'luce_series.pkl', 'rb')); bt = pd.read_csv(C + 'luce_boots.csv')
    idx = pd.date_range('2006-11-01', '2007-05-09 23:50', freq='10min'); e0 = idx[0].value // 10**9; T = len(idx); Xs = []; ids = []; bid = []
    for k, d in S.items():
        if abs(bt[bt.id == k].dt.iloc[0] - 29.3) > .1: continue
        b = ((d.ep.values - e0) // 600).astype(int); ok = (b >= 0) & (b < T); A = np.full((T, 2), np.nan); M = np.full(T, -1)
        for c, (v, lo, hi) in enumerate((('Ta', -15, 40), ('RH', 5, 105))):
            x = d[v].values.astype(float); u = ok & np.isfinite(x) & (x > lo) & (x < hi); s = np.bincount(b[u], x[u], T); w = np.bincount(b[u], minlength=T); A[w > 0, c] = s[w > 0] / w[w > 0]
        M[b[ok]] = d.boot.values[ok]                                # last boot seen in the bin
        Xs.append(A); ids.append(k); bid.append(M)
    X = np.stack(Xs, 1); bid = np.stack(bid, 1)
    # drop broken sensors: robust z of the node against the network median
    med = np.nanmedian(X, 1, keepdims=True); r = X - med; bad = np.zeros(X.shape[1:], bool)
    sc = np.nanmedian(np.abs(r), 0); print('median abs deviation per node (T, RH):', np.round(np.nanquantile(sc, [.1, .5, .9, 1], 0), 2).tolist()); bad = sc > np.nanmedian(sc, 0) * 4
    X[:, bad] = np.nan; X[np.abs(r) > np.array([12, 45])] = np.nan
    keep = ~bad.any(1); pack('LUCE', X[:, keep], idx, 144, ['T', 'RH'], np.array(ids)[keep]); out['LUCE']['boot'] = bid[:, keep]

if len(sys.argv) == 1: first()

# WOW-BE, 10 min
W = pd.concat([pd.read_csv(D + f'wowb_{m}.csv', header=None, names=['s', 't', 'c', 'Tf', 'RH', 'P', 'Pa', 'la', 'lo', 'al'], usecols=['s', 't', 'c', 'Tf', 'RH', 'P', 'Pa', 'la', 'lo'], dtype={'s': 'category'}) for m in ('2025_10', '2025_11', '2025_12')])
W['P'] = W.P.where(W.P.between(28, 31.5), W.Pa); W['s'] = W.s.astype(str).astype('category'); ts = pd.to_datetime(W.t, format='%Y-%m-%d %H:%M:%S').values.astype('datetime64[s]').astype('int64'); tc = pd.to_datetime(W.c, format='%Y-%m-%d %H:%M:%S').values.astype('datetime64[s]').astype('int64')
lag = pd.DataFrame(dict(s=W.s.values, lag=ts - tc)).groupby('s', observed=True).lag.agg(['median', 'size', lambda x: np.quantile(x, .99) - np.quantile(x, .01)]); lag.columns = ['median_s', 'n', 'spread_s']; lag.to_csv(C + 'wow_clock_error.csv')
q = lag[lag.n > 1000]; print('WOW-BE stations', len(q), 'reported minus received time: |median|>5 min %.3f, >50 min %.3f' % ((q.median_s.abs() > 300).mean(), (q.median_s.abs() > 3000).mean()))
idx = pd.date_range('2025-10-01', '2025-12-31 23:50', freq='10min'); e0 = idx[0].value // 10**9; T = len(idx); code = W.s.cat.codes.values; NS = len(W.s.cat.categories); b = ((ts - e0) // 600).astype('int64'); ok = (b >= 0) & (b < T)
Z = []
for v, lo, hi, fn in (('Tf', -4, 104, lambda x: (x - 32) / 1.8), ('RH', 10, 100.5, lambda x: x), ('P', 28, 31.5, lambda x: x * 33.8639)):
    x = W[v].values.astype(float); u = ok & np.isfinite(x) & (x > lo) & (x < hi); k = b[u] * NS + code[u]; s = np.bincount(k, fn(x[u]), T * NS); w = np.bincount(k, minlength=T * NS); a = np.full(T * NS, np.nan); a[w > 0] = s[w > 0] / w[w > 0]; Z.append(a.reshape(T, NS))
X = np.stack(Z, -1); cov = np.isfinite(X).mean(0); print('coverage quantiles', np.round(np.quantile(cov[(cov > .05).any(1)], [.1, .25, .5, .75], 0), 2).tolist(), (cov > .05).any(1).sum()); good = (cov[:, :2] > .85).all(1) & (lag['median_s'].reindex(W.s.cat.categories).abs() < 300).values
med = np.nanmedian(X[:, good], 1, keepdims=True); r = X - med; sc = np.nanmedian(np.abs(r - np.nanmedian(r, 0)), 0); lim = np.nanmedian(sc[good], 0) * 4; print('coverage ok', good.sum(), 'spread', np.round(np.nanquantile(sc[good], [.1, .5, .9], 0), 2).tolist()); X[:, ~((sc[:, 2] < lim[2]) & (cov[:, 2] > .5)), 2] = np.nan; good &= (sc[:, :2] < lim[:2]).all(1) & (np.nanstd(X, 0)[:, :2] > [1, 3]).all(1)
loc = W.groupby('s', observed=True)[['la', 'lo']].median().reindex(W.s.cat.categories)
g = np.where(good)[0]; g = g[~loc.iloc[g].round(3).duplicated().values]; dup = []
for i in g:                                                    # the same weather station can upload under two identities
    if all(np.nanmean(np.abs(X[:, i, 0] - X[:, j, 0]) < 1e-3) < .5 for j in dup): dup.append(i)
print('after quality', good.sum(), 'after duplicates', len(dup))
g = np.array(dup)[np.random.default_rng(0).permutation(len(dup))[:40]]; pack('WOW-BE', X[:, g], idx, 144, ['T', 'RH', 'P'], [f'w{i}' for i in g]); out['WOW-BE']['loc'] = loc.iloc[g].values
print('nodes with pressure', int(np.isfinite(out['WOW-BE']['X'][..., 2]).any(0).sum()))
pickle.dump(out, open(C + 'nets.pkl', 'wb')); print('done')
