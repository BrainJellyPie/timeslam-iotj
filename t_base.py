"""All comparison methods on two small cases with simulated reboots."""
import pickle, time, numpy as np
from core import *; from baselines import *; from gnnsync import gnnsync
nets = pickle.load(open('.cache/nets.pkl', 'rb'))
for nm, t0 in (('Novi Sad', 24 * 40), ('Beijing AQ', 24 * 200)):
    for an in (.02, .10):
        segs, T, N, h0, hy, Z, P = build(nets[nm], t0, 45, 28, 0, 12, sim=dict(anch=an)); per = 24; pb = Problem(segs, T, N, h0, hy); R = {}; t = time.time(); pr = pairs(segs, per); print(nm, an, 'pairs %.1f' % (time.time() - t))
        for k, f in {'clim': lambda: clim(pb), 'clim+': lambda: clim(pb, True), 'ncc': lambda: ncc(pb), 'ncc+': lambda: ncc(pb, True), 'dtw': lambda: dtw(pb), 'dtw+': lambda: dtw(pb, True), 'greedy': lambda: greedy(segs, T, N, per), 'greedy+': lambda: greedy(segs, T, N, per, True), 'mst': lambda: mst(segs, T, N, *pr), 'mst+': lambda: mst(segs, T, N, *pr, True), 'transync': lambda: transync(segs, T, *pr, per), 'cemp': lambda: cemp(segs, T, *pr, per), 'gnnsync': lambda: gnnsync(segs, T, *pr, per)}.items():
            t = time.time(); x = f(); m = metrics(segs, x, per); print('   %-9s acc %.3f mae %.1f  %.1fs' % (k, m['acc'], m['mae'], time.time() - t), flush=True)
