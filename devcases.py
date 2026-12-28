"""Development cases, in which the settings of all methods are chosen: Novi Sad 2016, Beijing 2013 and 2014, LUCE November and December 2006."""
import pickle, numpy as np
from core import *
CASES = [('Novi Sad', 24 * d, 45, 12, 1, i) for i, d in enumerate((40, 140, 250))] + [('Beijing AQ', 24 * d, 45, 12, 1, 3 + i) for i, d in enumerate((60, 250, 450))] + [('LUCE', 24 * 30, 28, 16, 6, 6), ('LUCE', 24 * 30, 28, 16, 6, 7)]; _N = None


def devcase(c):
    global _N
    if _N is None: _N = pickle.load(open('.cache/nets.pkl', 'rb'))
    nm, t0, days, N, th, sd = CASES[c]; return build(_N[nm], t0, days, 28, sd, N, var=[0, 1] if nm == 'LUCE' else None, thin=th)


def devanchors(segs0, c, a):
    K = len(segs0); s = set(np.random.default_rng(500 + CASES[c][5]).permutation(K)[:max(1, round(a * K))].tolist()); return [dict(q, a=i in s) for i, q in enumerate(segs0)]
