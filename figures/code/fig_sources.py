"""What each part contributes: one part taken away at a time, the choice between complete maps, and the time information of the field."""
from figlib import *
style(); H = 2.12; fig, I = canvas(H); O = list({(r['net'], r['rep'], r['a']): r for r in rows('v4/ours_*.jsonl')}.values()); A = rows('v4/abl_*.jsonl'); Q = rows('seq2_*.jsonl'); base = {(r['net'], r['rep'], r['a']): r['acc'] for r in O}; info = json.load(open(DATA + 'theory_info.json'))
V = [('no joint map', 'Map from the anchors only'), ('no order', 'Order not used'), ('one map', 'One map, revised'), ('one', 'One map, fixed'), ('many', 'Several maps, fixed')]
def pick(a): return [(r['v'], r['net'], r['rep'], r['acc'], base[r['net'], r['rep'], a]) for r in A + Q if r['a'] == a]
C = LSC.from_list('l', ['#D08A80', '#E0B287', '#F0DDB9', '#F6F4EF', '#DCE7EA', '#BCD4D6', '#9CC2C0']); nm = mpl.colors.TwoSlopeNorm(0, -10, 4); y0, hh, yt = .20, 1.52, 1.985; NR = len(V); TOP = NR + 1.14
def fmt(v): return ('%+.1f' % v).replace('-', '\u2212')
def cell(a, x, r_, t, col, bold=False, w=1.): a.add_patch(FancyBboxPatch((x + .03, r_ + .05), w - .06, .90, boxstyle='round,pad=0,rounding_size=.07', fc=col, ec='none', mutation_aspect=.5, zorder=2)); a.text(x + w / 2, r_ + .53, t, ha='center', va='center', fontsize=SMALL, family='InterFigS' if bold else 'InterFig', zorder=3)


xa, wa = 1.66, 2.70; a = I(xa, y0, wa, hh); R1, R2 = pick(1), pick(.02); X = [0, 1, 2, 3, 4, 5.2, 6.2]
def val(R, v, n): d = [np.mean([(p - q) * 100 for vv, nn, k, p, q in R if vv == v and nn == m]) for m in ([n] if n else ORDER)]; return float(np.mean(d))
tot = lambda R, n: float(np.mean([np.mean([b for (m_, k_), b in {(m, k): b for _, m, k, _, b in R}.items() if m_ == m2]) for m2 in ([n] if n else ORDER)])) * 100
for r_, (v, _) in enumerate(V):
    for x, (R, n) in zip(X, [(R1, n) for n in ORDER] + [(R1, None), (R2, None)]): m = val(R, v, n); cell(a, x, r_, fmt(m), C(nm(np.clip(np.sign(m) * np.sqrt(abs(m)), -10, 4))))
for x, (R, n) in zip(X, [(R1, n) for n in ORDER] + [(R1, None), (R2, None)]): cell(a, x, NR + .14, '%.1f' % tot(R, n), tint(NET[n], .13) if n else tint(TEAL, .16))
a.set_xlim(0, 7.2); a.set_ylim(TOP, 0); a.axis('off'); a.plot([0, 5], [NR + .07] * 2, color=MUTE, lw=.55); a.plot([5.2, 7.2], [NR + .07] * 2, color=MUTE, lw=.55)
for j, n in enumerate(ORDER): a.text(j + .5, -.13, {'Beijing AQ': 'Beij.', 'Freiburg': 'Freib.', 'Lausanne': 'Laus.', 'Brussels': 'Bruss.', 'Novi Sad': 'Novi S.'}[n], ha='center', va='baseline', fontsize=7.5, color=txt(NET[n]))
a.text(5.7, -.13, 'Mean', ha='center', va='baseline', fontsize=7.5, color=INK); a.text(6.72, -.13, 'At 2%', ha='center', va='baseline', fontsize=7.5, color=INK)
for r_, (_, l) in enumerate(V): a.text(-.09, r_ + .53, l, ha='right', va='center', fontsize=SMALL)
a.text(-.09, NR + .67, 'Time-SLAM (%)', ha='right', va='center', fontsize=SMALL); head(fig, .04, yt, 'a', 'Change of the accuracy in percentage points, one anchor')
print({v: [round(val(R1, v, n), 1) for n in ORDER + [None]] + [round(val(R2, v, None), 1)] for v, _ in V})
# b: accuracy of all candidate maps against the deficit of their sum E
L = [r for r in O if r['a'] == 1]; b = I(4.80, .36, .98, 1.36); rg = np.random.default_rng(3)
for r in L:
    ev = np.array(r['ev']); d = np.maximum(ev.max() - ev, 1.) ; k = r['pick']; o = np.arange(len(ev)) != k; b.scatter(d[o], np.array(r['accs'])[o] * 100, s=6 * MS[r['net']] ** 2, marker=MARK[r['net']], color=NET[r['net']], alpha=.75, lw=0, zorder=3)
b.scatter([1.] * len(L), [r['accs'][r['pick']] * 100 for r in L], s=13, marker='o', color='none', ec=INK, lw=.7, zorder=4)
b.set_xscale('log'); b.set_xlim(.6, 3e4); b.set_ylim(0, 107); b.set_yticks([0, 25, 50, 75, 100]); b.set_yticklabels(['0', '', '50', '', '100']); [b.axhline(y, color=HAIR, lw=.45, zorder=0) for y in (25, 50, 75, 100)]; b.set_xticks([1, 100, 10000]); b.set_xticklabels(['\u22641', '100', '10\u2009000']); b.xaxis.set_minor_locator(mpl.ticker.NullLocator()); b.set_xlabel('Deficit in E'); b.set_ylabel('Within 1 h (%)', labelpad=0); head(fig, 4.44, yt, 'b', 'Candidate maps')
# c: time information
c = I(6.20, .36, .87, 1.36); hr = np.arange(1, 97)
for n in ORDER: y = np.mean(info[n], 0); c.plot(hr, y, color=NET[n], lw=1.25, ls=DASH[n], zorder=3); c.plot([24], [y[23]], marker=MARK[n], ms=4.2 * MS[n], color=NET[n], mec='white', mew=.35, zorder=5)
c.set_yscale('log'); c.set_xlim(1, 96); c.set_ylim(.3, 130); c.set_yticks([1, 10, 100]); c.set_yticklabels(['1', '10', '100']); c.yaxis.set_minor_formatter(mpl.ticker.NullFormatter()); c.set_xticks([24, 48, 72, 96]); [c.axvline(x, color=HAIR, lw=.5, zorder=0) for x in (24, 48, 72)]; c.set_xlabel('Shift (h)'); c.set_ylabel('Information per hour', labelpad=0); head(fig, 5.86, yt, 'c', 'Time information')
save(fig, 'fig_sources')
