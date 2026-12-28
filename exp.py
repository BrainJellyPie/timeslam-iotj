"""Test periods, commissioning records, nodes and anchors of the main tests. The settings of all methods are chosen in other periods (devcases.py: Novi Sad 2016, Beijing 2013 and 2014, Lausanne November and December 2006).
Four candidate maps and the check of the common shift (ts4.py) were added after a first evaluation in these test periods; run_fresh.py and run_apart.py test the complete method on further cases."""
import os, pickle, numpy as np
from core import *
NETS = None
CFG = {  # name: (key, first test day, step in days, window days, commissioning days, nodes, variables, thinning to 1 h)
    'Freiburg': ('Freiburg', 28, 41, 45, 28, 16, None, 1), 'Novi Sad': ('Novi Sad', 396, 40, 45, 28, 12, None, 1), 'Beijing AQ': ('Beijing AQ', 761, 85, 45, 28, 12, None, 1),
    'Brussels': ('WOW-BE', 21, 5.7, 30, 21, 16, [0, 1], 6), 'Lausanne': ('LUCE', 62, 14, 28, 28, 16, None, 6)}
ORDER = list(CFG); REPS = 8

def case(name, rep, sim=None, days=None, N=None, var='cfg', hyk=None, thin=None, prev=None):
    global NETS
    if NETS is None: NETS = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache/nets.pkl'), 'rb'))
    k, d0, st, w, pv, n, v, th = CFG[name]; th = thin or th; per = NETS[k]['per_day'] // th; t0 = int((d0 + int(rep * st)) * per)
    return build(NETS[k], t0, days or w, prev or pv, 7000 + rep, N or n, var=v if var == 'cfg' else var, sim=sim, thin=th, hyk=hyk)

def anchors(segs, seed, a):
    """a < 1: share of segments; otherwise a number of segments. The order of the draw is the same for all levels, so that levels are nested."""
    K = len(segs); m = int(a) if a >= 1 or a == 0 else max(1, int(round(a * K))); p = np.random.default_rng(90000 + seed).permutation(K); s = set(p[:m].tolist())
    return [dict(q, a=i in s) for i, q in enumerate(segs)]
