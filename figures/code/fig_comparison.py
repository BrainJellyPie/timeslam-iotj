"""Time-SLAM and the comparison methods on the five networks with simulated reboots."""
from figlib import *
style(); H = 2.22; fig, I = canvas(H); R = rows('base_classic_*.jsonl') + rows('base_gnn_*.jsonl') + rows('base_emb_*.jsonl') + rows('v4/ours_*.jsonl') + [dict(r, m='transync+') for r in rows('sync_test_*.jsonl')]; D = {(r.get('m', 'Time-SLAM'), r['net'], r['a'], r['rep'], 0): r['acc'] * 100 for r in R}; D.update({(r['m'], r['net'], 1, r['rep'], r['d']): r['acc'] * 100 for r in rows('one_*.jsonl')}); D.update({('several+', r['net'], r['a'], r['rep'], r['d']): r['accE'] * 100 for r in rows('seqrec_test_*.jsonl')}); LV = [1, .01, .02, .05, .10]; y0 = .36
M = [('clim', 'Daily pattern'), ('dtw', 'DTW'), ('ncc', 'Correlation'), ('gnnsync', 'GNNSync'), ('cemp', 'CEMP'), ('transync', 'TranSync'), ('mst', 'Spanning tree'), ('ts2vec', 'TS2Vec'), ('softclt', 'SoftCLT'), ('mantis', 'Mantis'), ('supervised', 'Contrastive net'), ('greedy', 'Sequential'), ('Time-SLAM', 'Time-SLAM')]
val = lambda m, a, n=None: np.array([v for k, v in D.items() if k[0] == m and k[2] == a and (n is None or k[1] == n)])
sc = {m: max(val(m, .02).mean() if len(val(m, .02)) else -1, val(m + '+', .02).mean() if len(val(m + '+', .02)) else -1) for m, _ in M}; M = sorted(M, key=lambda z: sc[z[0]])
a = I(.98, y0, 1.36, 1.675)
for i, (m, l) in enumerate(M):
    if i % 2 == 0: a.axhspan(i - .5, i + .5, color='#F8F6F1', lw=0, zorder=0)
    v, p = val(m, .02), val(m + '+', .02); ours = m == 'Time-SLAM'; q = p if len(p) else v; mm = m + '+' if len(p) else m
    if len(p): a.plot([v.mean(), p.mean()], [i, i], color=tint(SLATE, .38), lw=2., zorder=2, solid_capstyle='round')
    for j, n in enumerate(ORDER): z = val(mm, .02, n); a.scatter([np.mean(z)], [i + (j - 2) * .12], s=8.5 * MS[n] ** 2, marker=MARK[n], color=TEAL if ours else '#6B7682', ec='white', lw=.3, zorder=7)
    if not ours: a.scatter([v.mean()], [i], s=17, color='white', ec=INK, lw=.9, zorder=4)
    if len(p) or ours: a.plot([q.mean()] * 2, [i - .40, i + .40], color=INK, lw=1.8, zorder=6, solid_capstyle='butt')
a.set_xlim(-3, 103); a.set_ylim(-.55, len(M) - .45); a.set_yticks(range(len(M))); a.set_yticklabels([l for _, l in M]); a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False); a.set_xticks([0, 25, 50, 75, 100]); a.set_xticklabels(['0', '', '50', '', '100']); [a.axvline(x, color=HAIR, lw=.45, zorder=.5) for x in (0, 25, 50, 75, 100)]; a.set_xlabel('Segments within 1 h (%)'); head(fig, .04, 2.08, 'a', '2% anchors')
a.scatter([66], [1.0], s=17, color='white', ec=INK, lw=.9, zorder=8); a.plot([66] * 2, [-.36, .36], color=INK, lw=1.8, zorder=8, solid_capstyle='butt'); [a.text(70, y - .02, s, fontsize=SMALL, va='center', zorder=8, bbox=dict(fc=b_, ec='none', pad=.2)) for y, s, b_ in ((1.0, 'without', 'white'), (0., '+ order', '#F8F6F1'))]
S = [('Time-SLAM', 'Time-SLAM', TEAL, '-', 1.9), ('several+', 'Sequential + order, best of eight', BRICK, (0, (5, 1.2)), 1.3), ('mst+', 'Spanning tree + order', OCHRE, (0, (1.6, .8)), 1.4), ('transync+', 'TranSync + order', PLUM, (0, (5, 1.1, 1.3, 1.1)), 1.2), ('greedy', 'Sequential', SLATE, (0, (2.6, 1.6)), 1.)]; pw, gx, ph, xb = .735, .13, 1.485, 2.86
for q, n in enumerate(ORDER):
    x = xb + q * (pw + gx); ax = I(x, y0, pw, ph); X = np.arange(5)
    for z, (m, l, col, ls, lw) in enumerate(S[::-1]): y = [np.mean(val(m, a_, n)) if len(val(m, a_, n)) else np.nan for a_ in LV]; ax.plot(X, y, color=col, lw=lw, ls=ls, zorder=3 + z, clip_on=False); ax.plot(X, y, ls='', marker='o', ms=3.6 if m == 'Time-SLAM' else 2.7, color=col, mec='white', mew=.3, zorder=3.5 + z, clip_on=False)
    ax.set_xlim(-.3, 4.2); ax.set_ylim(0, 107); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(['0', '', '50', '', '100'] if q == 0 else []); ax.set_xticks(X); ax.set_xticklabels(['one', '1', '2', '5', '10']); [ax.axhline(y_, color=HAIR, lw=.45, zorder=0) for y_ in (25, 50, 75, 100)]; ax.plot([3.9], [6.5], marker=MARK[n], ms=4.6 * MS[n], color='#6B7682', mec='white', mew=.3, zorder=9)
    if q == 0: ax.set_ylabel('Segments within 1 h (%)', labelpad=.5)
    if q == 2: ax.set_xlabel('Anchors (one segment, or % of the segments)')
    head(fig, 2.50 if q == 0 else x - .07, y0 + ph + .045, 'bcdef'[q], SHORT[n], gap=.118)
hd = [mpl.lines.Line2D([], [], color=c, marker='o', ms=3.2, lw=lw, ls=ls, mec='white', mew=.3, label=l) for _, l, c, ls, lw in S]; fig.legend(handles=hd, loc='lower right', bbox_to_anchor=(1 - .05 / FULL, 2.065 / H), ncols=5, columnspacing=.7, handlelength=1.75, handletextpad=.3); save(fig, 'fig_comparison')
