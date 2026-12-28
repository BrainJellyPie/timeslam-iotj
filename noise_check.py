"""Noise level of the nodes from the undated boots. Readings inside a boot are consecutive, so their second differences need no date.
White noise of variance s2 adds 6 s2 to the variance of a second difference; the excess over the commissioning record gives s2, and the
noise model (lag-one correlation, innovation covariance, level) is updated in closed form."""
import numpy as np


def second_diff(Y):
    d = Y[2:] - 2 * Y[1:-1] + Y[:-2]; return d


def robust_var(d):                                                                 # interquartile range, so that rare jumps do not count
    d = d[np.isfinite(d)]; q = np.percentile(d, [25, 75]); return ((q[1] - q[0]) / 1.349) ** 2


def adapt(hy, segs, P, floor=0.):
    """hy: parameters, segs: undated boots in standardized units, P: standardized commissioning record (time, node, variable)."""
    C = hy['C']; s2 = np.zeros(C); D = [second_diff(q['y']) for q in segs if q['L'] >= 3]; D = np.concatenate(D); R = second_diff(P).reshape(-1, C)
    for c in range(C): s2[c] = max(0., (robust_var(D[:, c]) - robust_var(R[:, c])) / 6)
    s2 = np.where(s2 > floor * hy['Se'], s2, 0.); nu, phi, Su, Se = hy['nu'], hy['phi'], hy['Su'], hy['Se']
    U = Su * nu / (nu - 2); G = U / (1 - np.outer(phi, phi)); G2 = G + np.diag(s2); g, g2 = np.diag(G), np.diag(G2); ph2 = phi * g / g2; F, F2 = np.diag(phi), np.diag(ph2)
    U2 = G2 - F2 @ (F @ G).T - (F @ G) @ F2.T + F2 @ G2 @ F2.T; U2 = (U2 + U2.T) / 2
    return {**hy, 'phi': ph2, 'Su': U2 * (nu - 2) / nu, 'Se': Se + s2}, s2 / Se
