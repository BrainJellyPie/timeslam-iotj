"""Test protocol of the complete method: the noise check acts where the excess is more than a fifth of the noise variance, and maps grown without the anchors are compared at every anchor level."""
import functools, exp as _e, core
from exp import *
from noise_check import adapt
FLOOR = .2
from ts4 import timeslam4 as timeslam
def checked(z): segs, T, N, h0, hy, Z, P = z; h2, s = adapt(hy, segs, P, FLOOR); h2 = dict(h2, excess=np.where(s > 0, s, 0.)); return segs, T, N, h0, h2, Z, P
def case(*a, **k): return checked(_e.case(*a, **k))
def seed_of(n, r): return 100 * ORDER.index(n) + r
def todo(fn, keys): return {tuple(json.dumps(json.loads(l)[k]) for k in keys) for l in open(fn)} if os.path.exists(fn) else set()
import json
