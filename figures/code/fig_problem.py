"""The problem: segments of the Lausanne archive without dates, and the same segments dated from one known start."""
from figlib import *; import pandas as pd
style(); H = 2.62; fig, I = canvas(H); d = np.load(DATA + 'real3/s0_0.npz'); t0, est, back, L, node, Y, T, anc = d['s'], d['est'], d['back'], d['L'], d['node'], d['Y'], int(d['T']), d['anc']; N = node.max() + 1; per = 72; off = np.r_[0, np.cumsum(L)]; tot = np.array([t0[node == n].size for n in range(N)]); order = np.argsort(-tot, kind='stable'); rank = np.argsort(order); lo, hi = np.nanquantile(Y, [.02, .98]); norm = mpl.colors.Normalize(lo, hi); err = np.abs(est - t0) * 20; wrong = (err > 60) & ~anc; print('wrong', wrong.sum(), 'of', (~anc).sum(), 'nodes', N, 'anchor node', rank[node[anc][0]], 'length h', L[anc] / 3)


def strips(ax, st, mark=False):
    img = np.full((N * 5, T), np.nan)
    for i in range(len(L)): r = rank[node[i]]; v = Y[off[i]:off[i + 1]]; s = max(0, int(round(st[i]))); e = min(T, s + L[i]); img[r * 5:r * 5 + 5, s:e] = v[:e - s]
    ax.imshow(img, extent=(0, T / per, N, 0), aspect='auto', cmap=HEAT, norm=norm, interpolation='antialiased', zorder=2)
    for i in range(len(L)):
        r = rank[node[i]]
        if mark and wrong[i]: ax.plot([st[i] / per, min(T, st[i] + max(L[i], 60)) / per], [r + .5] * 2, color=INK, lw=1.5, zorder=5, solid_capstyle='butt')
        else: ax.plot([st[i] / per] * 2, [r + .05, r + .95], color=INK, lw=.45, zorder=3)
    ax.set_xlim(0, T / per); ax.set_ylim(N, 0); ax.set_yticks([20, 40, 60]); ax.set_ylabel('Station'); ax.set_xticks([0, 31, 59, 90, 120]); ax.set_xticklabels([])


x0, wa, h, yt = .42, 4.62, .935, 2.50
a = I(x0, 1.505, wa, h); strips(a, back); head(fig, .04, yt, 'a', 'Segments of 65 stations packed one after another, dates unknown')
b = I(x0, .34, wa, h); strips(b, est, True); b.set_xticklabels(['Jan 1', 'Feb 1', 'Mar 1', 'Apr 1', 'May 1']); head(fig, .04, 1.335, 'b', 'The same segments dated by Time-SLAM with one known start')
i = np.where(anc)[0][0]; b.plot((est[i] + L[i] / 2) / per, rank[node[i]] + .5, marker='v', ms=6., mfc=OCHRE, mec=INK, mew=.6, zorder=6)
cax = I(x0 + wa + .05, .34, .07, 2.10); cb = fig.colorbar(mpl.cm.ScalarMappable(norm, HEAT), cax=cax); cb.outline.set_linewidth(.5); cb.ax.tick_params(length=1.8, pad=1.3); cb.set_label('Temperature (°C)', labelpad=1.5)
bt = pd.read_csv(ROOT + '/../.cache/luce_boots.csv'); bt = bt[(bt.dt - 29.3).abs() < .1]; c = I(6.05, .34, 1.02, 2.10); up = np.sort(np.maximum(bt.up_h.values, 1 / 60)); dn = np.sort(np.maximum(bt.down_h.dropna().values, 1 / 60)); g = np.logspace(np.log10(1 / 60), np.log10(3000), 300)
for v, col, ls in ((up, NAVY, '-'), (dn, BRICK, (0, (4, 1.5)))): c.plot(g, (1 - np.searchsorted(v, g, side='right') / len(v)) * 100, color=col, lw=1.4, ls=ls, zorder=4)
c.axvline(.5, color=MUTE, lw=.7, ls=(0, (1.5, 1.5)), zorder=1); c.text(.62, 97, '30 min', fontsize=SMALL, color=MUTE, va='center')
c.set_xscale('log'); c.set_xlim(1 / 60, 3000); c.set_ylim(0, 103); c.set_xticks([1, 24, 720]); c.set_xticklabels(['1 h', '1 d', '30 d']); c.xaxis.set_minor_locator(mpl.ticker.NullLocator()); c.set_yticks([0, 25, 50, 75, 100]); c.set_yticklabels(['0', '', '50', '', '100']); [c.axhline(y, color=HAIR, lw=.45, zorder=0) for y in (25, 50, 75, 100)]; c.set_xlabel('Duration x', labelpad=0); c.set_ylabel('Longer than x (%)', labelpad=0); c.text(1.9, 33, 'segments', color=txt(NAVY), fontsize=SMALL); c.text(.022, 8, 'gaps', color=txt(BRICK), fontsize=SMALL, va='center'); head(fig, 5.62, yt, 'c', 'Segments and gaps')
print('segments', len(bt), 'gaps', len(dn), 'nodes', bt.id.nunique(), 'segments shorter than 30 min %.1f %%' % (100 * np.mean(up < .5)), 'shorter than 1 h %.1f' % (100 * np.mean(up < 1)))
save(fig, 'fig_problem')
