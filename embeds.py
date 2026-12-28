"""Per-step embeddings of every segment for the representation-learning baselines (official TS2Vec, SoftCLT, Mantis; a supervised cross-node encoder)."""
import sys, os, time, pickle, numpy as np
W = os.path.dirname(os.path.abspath(__file__)); M = sys.argv[1]; R = W + '/.cache/repos/'
if M == 'ts2vec': sys.path.insert(0, R + 'ts2vec')
if M == 'softclt': sys.path.insert(0, R + 'softclt/softclt_ts2vec')
import torch, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(1)
if M == 'ts2vec': from ts2vec import TS2Vec
if M == 'softclt':
    import types, pandas; tb = types.ModuleType('torch.utils.tensorboard'); tb.SummaryWriter = type('SummaryWriter', (), {'__init__': lambda s, *a, **k: None, 'add_scalar': lambda s, *a, **k: None, 'close': lambda s: None, 'flush': lambda s: None}); sys.modules['torch.utils.tensorboard'] = tb; sys.modules.setdefault('bottleneck', types.ModuleType('bottleneck'))      # training curves and the anomaly task are not needed
    from soft_ts2vec import TS2Vec
sys.path.insert(0, W); from exp import *; from devcases import devcase, CASES
D = 32; out = W + f'/.cache/emb/{M}/'; os.makedirs(out, exist_ok=True)

def pca(X, d=D):
    m = X.mean(0); U, S, V = np.linalg.svd(X[np.random.default_rng(0).permutation(len(X))[:6000]] - m, full_matrices=False); return m, V[:d].T

def norm(Z): Z = Z - Z.mean(0); return Z

class Enc(nn.Module):
    def __init__(s, C, h=48, d=D, dep=6):
        super().__init__(); s.i = nn.Linear(2 * C, h); s.c = nn.ModuleList([nn.Conv1d(h, h, 3, padding=2 ** k, dilation=2 ** k) for k in range(dep)]); s.d = nn.ModuleList([nn.Conv1d(h, h, 1) for _ in range(dep)]); s.o = nn.Linear(h, d)
    def forward(s, x):
        m = torch.isfinite(x).float(); x = torch.nan_to_num(x); x = x - (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1); h = s.i(torch.cat([x, m], -1)).transpose(1, 2)
        for c, d in zip(s.c, s.d): h = h + d(F.gelu(c(h)))
        return F.normalize(s.o(h.transpose(1, 2)), dim=-1)

def supervised(P, per, steps=400):
    """InfoNCE on the commissioning record: readings of two nodes at the same time are positives, other times of the same crop and batch are negatives."""
    torch.manual_seed(0); r = np.random.default_rng(0); T, N, C = P.shape; X = torch.tensor(P, dtype=torch.float32); net = Enc(C); op = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(op, 4e-3, steps)
    for it in range(steps):
        L = int(r.integers(per // 3, 3 * per)); B = 12; s = r.integers(0, T - L, B); a = np.array([r.permutation(N)[:2] for _ in range(B)]); xa = torch.stack([X[s_:s_ + L, i] for s_, i in zip(s, a[:, 0])]); xb = torch.stack([X[s_:s_ + L, i] for s_, i in zip(s, a[:, 1])])
        j = r.integers(0, L, (B, 6)); za = net(xa)[torch.arange(B)[:, None], torch.tensor(j)].reshape(-1, D); zb = net(xb)[torch.arange(B)[:, None], torch.tensor(j)].reshape(-1, D); t = torch.tensor((s[:, None] + j).ravel()); lg = za @ zb.T / .07; near = ((t[:, None] - t[None]).abs() <= 1) & ~torch.eye(len(t), dtype=bool); lg = lg.masked_fill(near, -1e4); y = torch.arange(len(t)); loss = (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2; op.zero_grad(); loss.backward(); op.step(); sch.step()
    net.eval(); return net

def run(name, rep):
    f = out + f'{name}_{rep}.pkl'
    if os.path.exists(f): return
    segs, T, N, h0, hy, Z, P = devcase(rep) if name == 'dev' else case(name, rep); per = hy['per_day']; ys = [q['y'].astype(np.float32) for q in segs]; C = P.shape[2]; t = time.time(); np.random.seed(rep); torch.manual_seed(rep)
    if M in ('ts2vec', 'softclt'):
        X = P.transpose(1, 0, 2).astype(np.float32); H_ = X.shape[1] // 2; X = np.concatenate([X[:, :H_], X[:, -H_:]]); X = X[np.isfinite(X).any(-1).mean(1) > .5]; kw = dict(input_dims=C, device='cpu', output_dims=320, batch_size=16, max_train_length=10 * per)      # crops of at most ten days; the boots last a day and a half on average
        if M == 'ts2vec': m = TS2Vec(**kw); m.fit(X, n_iters=200)
        else:
            Xz = np.nan_to_num(X); G = Xz.reshape(len(Xz), -1); G = G / np.linalg.norm(G, axis=1, keepdims=True); S = G @ G.T; dist = 1 - S; dist = (dist - dist.min()) / (dist.max() - dist.min() + 1e-9); lab = 2 * .5 / (1 + np.exp(20 * dist)); np.fill_diagonal(lab, 1)
            m = TS2Vec(**kw, lambda_=.5, tau_temp=2, soft_temporal=True, soft_instance=True); m.fit(X, None, None, None, torch.tensor(lab, dtype=torch.float32), out + 'result', n_iters=200)
        E = [m.encode(y[None])[0] for y in ys]
    elif M == 'supervised':
        net = supervised(P, per)
        with torch.no_grad(): E = [net(torch.tensor(y)[None])[0].numpy() for y in ys]
    elif M == 'mantis':
        from mantis.architecture import Mantis8M
        global NET
        if 'NET' not in globals(): NET = Mantis8M.from_pretrained('paris-noah/Mantis-8M'); NET.eval()
        w = per; X = []; ix = []
        for i, y in enumerate(ys):
            y = np.where(np.isfinite(y), y, np.nan_to_num(np.nanmean(y, 0))); L = len(y); js = np.arange(0, L, 3); lo = np.clip(js - w // 2, 0, max(0, L - w)); ix.append((js, len(X)))
            for a in lo: v = y[a:a + w]; v = v if len(v) == w else np.pad(v, ((0, w - len(v)), (0, 0)), mode='edge'); X.append(v)
        X = torch.tensor(np.stack(X)).permute(0, 2, 1); B = []
        with torch.no_grad():
            for a in range(0, len(X), 256): x = F.interpolate(X[a:a + 256], size=512, mode='linear'); B.append(torch.cat([NET(x[:, [c]]) for c in range(C)], 1).numpy())
        B = np.nan_to_num(np.concatenate(B)); E = []                      # a constant window has no normalised value
        for (js, a), y in zip(ix, ys): E.append(np.stack([np.interp(np.arange(len(y)), js, B[a:a + len(js), k]) for k in range(B.shape[1])], 1))
    E = [np.nan_to_num(e) for e in E]
    if E[0].shape[1] > D: m_, V = pca(np.concatenate(E)); E = [(e - m_) @ V for e in E]
    else: m_ = np.concatenate(E).mean(0); E = [e - m_ for e in E]
    E = [(e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)).astype(np.float16) for e in E]; pickle.dump(E, open(f, 'wb')); print(M, name, rep, 'K', len(segs), round(time.time() - t, 1), 's', flush=True)

if __name__ == '__main__':
    if sys.argv[2] == 'dev':
        for c in range(len(CASES)): run('dev', c)
    else:
        for rep in eval(sys.argv[2]):
            for name in ORDER: run(name, rep)
