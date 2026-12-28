"""GNNSync with the authors' model and loss (He et al., ICLR 2024). Offsets of segment pairs become angles on a circle twice as long as the record; the solution is rotated onto the anchors."""
import os, sys, numpy as np, scipy.sparse as sp
W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W + '/.cache/repos/GNN_Sync/src')
import torch; torch.set_num_threads(1)
for k_ in ('script', 'ignore', 'unused', 'export', '_overload', 'script_method'):                                    # this torch release has no TorchScript; the library only uses it to compile, not to change results
    if not hasattr(torch.jit, k_): setattr(torch.jit, k_, lambda f=None, *a, **k: f if callable(f) else (lambda g: g))
if not hasattr(torch.jit, 'is_scripting'): torch.jit.is_scripting = lambda: False
from GNN_models import DIGRAC_Unroll_Sync
from metrics import calculate_upsets_and_confidence, calculate_upsets
from angular_baseline import spectral_baseline
from baselines import edges, refine, anchors_of

def gnnsync(segs, T, Sc, Of, per=24, epochs=1000, patience=200, seed=0, optim='sgd', polish=True, **kw):
    """Settings of the released code (1000 epochs, early stopping after 200, learning rate 0.005, five spectral steps)."""
    torch.manual_seed(seed); np.random.seed(seed); K = len(segs); I, J, o, s = edges(Sc, Of, **kw); P = 2 * T; ang = (-o * 2 * np.pi / P) % (2 * np.pi); ang[ang == 0] = 2 * np.pi - 1e-6      # A_ij = r_i - r_j
    A = sp.csr_matrix((ang, (I, J)), shape=(K, K)); f = np.asarray(spectral_baseline(A, True)).reshape(-1); At = torch.FloatTensor(A.toarray()); g = lambda v: torch.FloatTensor(v.reshape(-1, 1))
    if calculate_upsets(At, g(f)) > calculate_upsets(At.T, g(f)): f = -f
    X = g(f % (2 * np.pi)); ei = torch.LongTensor(np.array(A.nonzero())); ew = torch.FloatTensor(A.data); net = DIGRAC_Unroll_Sync(1, .5, 2, 16, 5, 1., False); opt = {'adam': torch.optim.Adam, 'sgd': torch.optim.SGD}[optim](net.parameters(), lr=.005, weight_decay=5e-4); best = (9e9, None); bad = 0
    for e in range(epochs):
        net.train(); r = net(ei, ew, X); loss, _ = calculate_upsets_and_confidence(At, r); opt.zero_grad(); loss.backward(); opt.step(); net.eval()
        with torch.no_grad(): r = net(ei, ew, X); l = float(calculate_upsets(At, r))
        if l < best[0]: best = (l, r.numpy().ravel().copy()); bad = 0
        else: bad += 1
        if bad >= patience: break
    r = best[1]; a, t0 = anchors_of(segs); t = t0 * 2 * np.pi / P; rot = np.angle(np.exp(1j * (t - r[a])).sum()); x = ((r + rot) % (2 * np.pi)) * P / (2 * np.pi); x = np.where(x > 1.5 * T, x - P, x)
    if polish: x[a] = t0; x = refine(x, I, J, o, s, a, t0, per)
    return np.clip(np.round(x), 0, [T - q['L'] for q in segs]).astype(int)
