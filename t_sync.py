"""Are the global synchronisation baselines implemented correctly? Planted offsets with a known share of right pairs, then the share of right pairs on the development data."""
import pickle, numpy as np
from core import *; import baselines as B; from gnnsync import gnnsync
nets = pickle.load(open('.cache/nets.pkl', 'rb')); per = 24
segs, T, N, h0, hy, Z, P = build(nets['Novi Sad'], 24 * 40, 45, 28, 0, 12, sim=dict(anch=.05)); K = len(segs); t = np.array([q['t'] for q in segs]); r = np.random.default_rng(0)
for good in (1., .8, .5, .3, .15, .08):
    Of = t[None] - t[:, None]; bad = np.triu(r.random((K, K)) > good, 1); rnd = np.triu(r.integers(-T // 2, T // 2, (K, K)), 1); Of = np.where(bad, rnd, np.triu(Of, 1)); Of = Of - Of.T; Sc = np.triu(r.random((K, K)), 1) + .1; Sc = np.triu(Sc, 1) + np.triu(Sc, 1).T
    print('planted share %.2f' % good, {k: round(metrics(segs, f(), per)['acc'], 3) for k, f in {'transync': lambda: B.transync(segs, T, Sc, Of, per), 'cemp raw': lambda: B.cemp(segs, T, Sc, Of, per, polish=False), 'cemp': lambda: B.cemp(segs, T, Sc, Of, per), 'gnn raw': lambda: gnnsync(segs, T, Sc, Of, polish=False), 'gnn adam': lambda: gnnsync(segs, T, Sc, Of), 'gnn sgd': lambda: gnnsync(segs, T, Sc, Of, optim='sgd')}.items()}, flush=True)
