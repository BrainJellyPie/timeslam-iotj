"""Is the greedy placement on embeddings implemented correctly? Planted embeddings: a random direction for every hour plus noise."""
import numpy as np
from devcases import *; import baselines as B
segs0, T, N, h0, hy, Z, P = devcase(0); per = 24; segs = devanchors(segs0, 0, .02); r = np.random.default_rng(0); D = 32
base = r.normal(size=(T, D)); k = np.exp(-np.arange(-12, 13) ** 2 / 2 / 3. ** 2); base = np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), 0, base); base /= np.linalg.norm(base, axis=1, keepdims=True)
for noise in (0, .1, .2, .4):
    E = [base[q['t']:q['t'] + q['L']] + noise * r.normal(size=(q['L'], D)) for q in segs]; E = [e / np.linalg.norm(e, axis=1, keepdims=True) for e in E]; print('noise', noise, {o: round(metrics(segs, B.greedy(segs, T, N, per, o, E, mino_h=8.), per)['acc'], 3) for o in (False, True)})
