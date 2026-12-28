"""Check without true times, confidence, and the recovered field."""
from figlib import *
style(); H = 2.25; fig, I = canvas(H); O = list({(r['net'], r['rep'], r['a']): r for r in rows('v4/ours_*.jsonl')}.values()); y0, h, yt = .37, 1.42, 1.885
# a: the first map and the chosen map, separated by whether the first two candidate maps agree
a = I(.42, y0, 1.42, h); rg = np.random.default_rng(1); G = {0: [], 1: [], 2: []}
FM = {(r['net'], r['rep']): r['first'] for r in rows('firstmap.jsonl')}; D1 = [dict(r, accs=[FM.get((r['net'], r['rep']), np.nan)]) for r in rows('one_*.jsonl') if r['m'] == 'Time-SLAM' and r['d'] == 1]; Q = [r for r in O if r['a'] != 0] + D1; print(len(Q), 'cases, first map missing', sum(r['agree'] < .95 and np.isnan(r['accs'][0]) for r in Q))
for r in Q:
    ok = r['agree'] >= .95
    for g, v in (((0, r['acc']),) if ok else ((1, r['accs'][0]), (2, r['acc']))): G[g].append(v * 100); a.scatter([g + rg.uniform(-.33, .33)], [v * 100], s=9 * MS[r['net']] ** 2, marker=MARK[r['net']], color=NET[r['net']], ec='white', lw=.3, zorder=4)
for g, c in ((0, TEAL), (1, BRICK), (2, TEAL)): a.axvspan(g - .44, g + .44, color=tint(c, .10), lw=0, zorder=0)
a.set_xlim(-.55, 2.55); a.set_ylim(0, 107); a.set_yticks([0, 25, 50, 75, 100]); a.set_yticklabels(['0', '', '50', '', '100']); [a.axhline(y, color=HAIR, lw=.45, zorder=.5) for y in (25, 50, 75, 100)]; a.set_xticks([0, 1, 2]); a.set_xticklabels(['agree', 'differ,\nfirst', 'differ,\nchosen']); a.tick_params(axis='x', length=0); a.set_ylabel('Within 1 h (%)', labelpad=.5); head(fig, .04, yt, 'a', 'First two maps')
print({g: (len(v), round(np.mean(v), 1), round(min(v), 1)) for g, v in G.items()}, 'chosen, 3 h', round(100 * min(r['acc3'] for r in Q), 1))
# b: only the most confident segments
b = I(2.38, y0, .98, h); P = {}
for r in O:
    if r['a'] != 1: continue
    z = np.load(DATA + f"v4/place/{r['net']}_{r['rep']}_{r['a']}.npz"); q = ~z['anc']; P.setdefault(r['net'], []).append((z['conf'][q], np.abs(z['est'] - z['true'])[q] <= 1, True))
for n in ORDER:
    c = np.concatenate([p for p, _, g in P[n] if g]); o = np.concatenate([o for _, o, g in P[n] if g]); s = np.argsort(-c, kind='stable'); k = np.arange(1, len(c) + 1); m = k >= 50; x, y = k[m] / len(c) * 100, (np.cumsum(o[s])[m] / k[m]) * 100; b.plot(x, y, color=NET[n], lw=1.25, ls=DASH[n], zorder=3); j = np.abs(x - 100).argmin(); b.plot(x[j], y[j], marker=MARK[n], ms=4 * MS[n], color=NET[n], mec='white', mew=.35, zorder=5, clip_on=False)
b.set_xlim(20, 101); b.set_ylim(84, 100.6); b.set_xticks([20, 60, 100]); b.set_yticks([85, 90, 95, 100]); [b.axhline(y, color=HAIR, lw=.45, zorder=0) for y in (85, 90, 95, 100)]; b.set_xlabel('Most confident (%)'); b.set_ylabel('Within 1 h (%)', labelpad=.5); head(fig, 2.02, yt, 'b', 'Confidence')
# c: recovered field
S = np.load(DATA + 'final/fig7_series.npz'); LINE = '#46A097'
def series(ax, k):
    t = S[k + '_day']; ax.fill_between(t, S[k + '_low'], S[k + '_high'], color=tint(TEAL, .34), lw=0, zorder=4.5); ax.plot(t, S[k + '_anchored'], color=OCHRE, lw=.85, zorder=3); ax.plot(t, S[k + '_true'], color=INK, lw=1.7, zorder=4); ax.plot(t, S[k + '_ours'], color=LINE, lw=.75, zorder=5)
    for u, v in S[k + '_anchors']: ax.plot([u, v], [-.035] * 2, transform=ax.get_xaxis_transform(), color=OCHRE, lw=2.4, solid_capstyle='butt', clip_on=False, zorder=6)
    ax.set_xlim(0, 45); ax.set_xticks([0, 15, 30, 45]); ax.tick_params(axis='x', pad=4.6)
c = I(3.98, y0, 1.62, h); series(c, 'beijing'); c.set_ylim(-6, 292); c.set_yticks([0, 100, 200]); c.set_xlabel('Day', labelpad=0); c.set_ylabel('PM$_{2.5}$ (µg/m³)', labelpad=.5); head(fig, 3.55, yt, 'c', 'Field recovered in Beijing')
hd = [mpl.lines.Line2D([], [], color=INK, lw=1.7), mpl.lines.Line2D([], [], color=LINE, lw=1.2), mpl.lines.Line2D([], [], color=OCHRE, lw=1.2)]; c.legend(hd, ['True clocks', 'Time-SLAM', 'Anchors only'], loc='upper left', bbox_to_anchor=(.0, 1.05), handlelength=1.1, labelspacing=.05, borderaxespad=.1)
# d: error of the field for the placements of three methods
F = rows('v4/field.jsonl'); VAR = {'Freiburg': ['temp.', 'hum.'], 'Novi Sad': ['temp.'], 'Beijing AQ': ['PM$_{2.5}$', 'NO$_2$', 'CO', 'O$_3$'], 'Brussels': ['temp.', 'hum.'], 'Lausanne': ['temp.', 'hum.']}; rw = [(n, k, v) for n in ORDER for k, v in enumerate(VAR[n])]; K = len(rw); d = I(6.25, y0, .82, h)
for i, (n, k, v) in enumerate(rw[::-1]):
    if not F: break
    q = [f for f in F if f['net'] == n and f['a'] == .02]; m = {s: np.mean([f[s][k] for f in q]) for s in ('Time-SLAM', 'DDTS + order', 'anchors only')}; d.plot([min(m.values()), max(m.values())], [i, i], color=tint(SLATE, .30), lw=1.8, zorder=2, solid_capstyle='round')
    for s, col, fc, mk in (('anchors only', OCHRE, 'white', 'o'), ('DDTS + order', BRICK, 'white', 's'), ('Time-SLAM', TEAL, TEAL, 'o')): d.scatter([m[s]], [i], s=13, marker=mk, color=fc, ec=col, lw=1., zorder=4)
d.set_xscale('log'); d.set_xlim(.0022, 2.2); d.set_xticks([.01, .1, 1]); d.set_xticklabels(['0.01', '0.1', '1']); d.xaxis.set_minor_locator(mpl.ticker.NullLocator()); d.set_yticks(range(K)); d.set_yticklabels([v for _, _, v in rw[::-1]]); [t.set_color(txt(NET[n])) for t, (n, _, _) in zip(d.get_yticklabels(), rw[::-1])]; d.set_ylim(-.6, K - .4); d.tick_params(axis='y', length=0); [d.axvline(x, color=HAIR, lw=.45, zorder=0) for x in (.01, .1, 1)]; d.set_xlabel('Error (s.d.)'); head(fig, 5.80, yt, 'd', 'Error of the field')
lg = [mpl.lines.Line2D([], [], marker=MARK[n], color=NET[n], ms=4.3 * MS[n], lw=0, mec='white', mew=.4, label=SHORT[n]) for n in ORDER] + [mpl.lines.Line2D([], [], marker='o', color=TEAL, ms=4., lw=0, label='Time-SLAM'), mpl.lines.Line2D([], [], marker='s', color=BRICK, mfc='white', ms=3.6, lw=0, mew=1., label='Sequential + order'), mpl.lines.Line2D([], [], marker='o', color=OCHRE, mfc='white', ms=4., lw=0, mew=1., label='Anchors only')]
fig.legend(handles=lg, loc='upper center', bbox_to_anchor=(.5, 1 - .02 / H), ncols=8, columnspacing=1.2, handlelength=1.); save(fig, 'fig_use')
