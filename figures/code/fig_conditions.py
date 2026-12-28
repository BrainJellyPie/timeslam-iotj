"""Operating range: one condition changed at a time."""
from figlib import *
style(); H = 2.33; fig, I = canvas(H); base = {(r['net'], r['rep'], r['a']): r['acc'] for r in rows('v4/ours_*.jsonl')}; gb = {(r['net'], r['rep'], r['a']): r['acc'] for r in rows('base_classic_*.jsonl') if r['m'] == 'greedy+'}; N3 = ORDER[:3]
T, G = {}, {}                                                                      # (condition, value, network) -> shares of Time-SLAM and of DDTS + order
def put(D, k, v): D.setdefault(k, []).append(v * 100)
seen = set()
for r in rows('v4/rob_*.jsonl') + [dict(r, f='len') for r in rows('len_*.jsonl')]:
    k = (r['f'], r['x'], r['net'], r['rep'])
    if k in seen: continue
    seen.add(k); f, x = ('reboot', f"{r['f']}{r['x']:g}") if r['f'] in ('common', 'day') else ('pad', .02) if r['f'] == 'pad' else ('pad', 1) if r['f'] == 'pad1' else (r['f'], r['x']); put(T, (f, x, r['net']), r['acc'])
for r in rows('base_robust_*.jsonl'): put(G, (r['f'], r['x'], r['net']), r['acc']) if r['m'] == 'greedy+' else None
for r in rows('extra_struct_*.jsonl'):
    k = (r['f'], r['x'], r['net'], r['rep'], 'g')
    if r['m'] == 'greedy+' and k not in seen: seen.add(k); put(G, ('reboot', f"{r['f']}{r['x']:g}", r['net']), r['acc'])
P = [('uptime', 'Mean time up (h)', [12, 18, 24, 36, 72], 36), ('downtime', 'Mean time off (h)', [2, 8, 24, 48], 8), ('nodes', 'Number of nodes', [2, 4, 8, 16], 16), ('reboot', 'Pattern of the reboots', ['single', 'common0.5', 'common1', 'day1'], 'single'), ('noise', 'Added noise (× node noise)', [0, .25, .5, 1., 2.], 0), ('len', 'Length of the record (days)', [3, 7, 14, 28], 28), ('lag', 'Age of the record (days)', [0, 90, 180], 0), ('pad', 'Limits of the period', ['exact', 'week'], 'exact')]
for r in rows('pad_*.jsonl'):
    k = ('pad', r['a'], r['net'], r['rep'], r['m'])
    if k in seen or r['a'] == 0 or r['m'] == 'Time-SLAM': continue
    seen.add(k); put(T if r['m'] == 'Time-SLAM' else G, ('pad', r['a'], r['net']), r['acc'])
LB = {'single': 'single', 'common0.5': 'half', 'common1': 'all', 'day1': 'day'}
pw, ph = 1.555, .72; gx = .145; mean = np.mean
for q, (f, ttl, xs, b0) in enumerate(P):
    c, r_ = q % 4, q // 4; x0, y0 = .44 + c * (pw + gx), 1.285 - r_ * 1.065; ax = I(x0, y0, pw, ph); [ax.axhline(y_, color=HAIR, lw=.45, zorder=.5) for y_ in (25, 50, 75, 100)]
    if f == 'pad':
        X = np.arange(4); nets = ORDER; ax.axvspan(-.45, .5, color='#F5F0E6', lw=0, zorder=0); ax.axvspan(1.55, 2.5, color='#F5F0E6', lw=0, zorder=0); cols = [('b', .02), ('w', .02), ('b', 1), ('w', 1)]
        for i, n in enumerate(nets):
            dx = (i - 2) * .15
            for k, (w, a_) in enumerate(cols):
                t = mean([base[n, z, a_] * 100 for z in range(8)]) if w == 'b' else (mean(T[('pad', a_, n)]) if ('pad', a_, n) in T else np.nan); g = mean([gb[n, z, a_] * 100 for z in range(8)]) if w == 'b' else (mean(G[('pad', a_, n)]) if ('pad', a_, n) in G else np.nan); ax.scatter([k + dx], [g], s=9 * MS[n] ** 2, marker=MARK[n], color='white', ec=NET[n], lw=.8, zorder=4); ax.scatter([k + dx], [t], s=15 * MS[n] ** 2, marker=MARK[n], color=NET[n], ec='white', lw=.4, zorder=5)
        ax.axvline(1.5, color=MUTE, lw=.5); ax.set_xticks(X); ax.set_xticklabels(['known', '±7 d', 'known', '±7 d']); ax.set_xlim(-.45, 3.45); ax.text(.5, 5, '2% anchors', fontsize=7.5, color=MUTE, ha='center'); ax.text(2.5, 5, 'one anchor', fontsize=7.5, color=MUTE, ha='center')
    else:
        X = np.arange(len(xs)); j0 = xs.index(b0); ax.axvspan(j0 - .40, j0 + .40, color='#F5F0E6', lw=0, zorder=0)
        for i, n in enumerate(N3):
            dx = (i - 1) * .13; RP = sorted({r['rep'] for r in rows('v4/rob_*.jsonl') if r['f'] == 'lag' and r['net'] == n and r['x'] == 90}) if f == 'lag' else range(3); t = [mean([base[n, z, .02] * 100 for z in RP]) if x == b0 else (mean(T[(f, x, n)]) if (f, x, n) in T else np.nan) for x in xs]; g = [mean([gb[n, z, .02] * 100 for z in range(3 if f != 'lag' else 8)]) if x == b0 else (mean(G[(f, x, n)]) if (f, x, n) in G else np.nan) for x in xs]
            if f in ('lag', 'len'): g = [np.nan] * len(xs)
            line = f != 'reboot'
            if line: ax.plot(X + dx, g, color=tint(NET[n], .85), lw=.8, ls=(0, (2.2, 1.4)), zorder=1.5); ax.plot(X + dx, t, color=NET[n], lw=1.3, zorder=4)
            ax.scatter(X + dx, g, s=10 * MS[n] ** 2, marker=MARK[n], color='white', ec=NET[n], lw=.8, zorder=4.5); ax.scatter(X + dx, t, s=17 * MS[n] ** 2, marker=MARK[n], color=NET[n], ec='white', lw=.5, zorder=5)
        ax.set_xticks(X); ax.set_xlim(-.5, len(xs) - .5); ax.set_xticklabels([LB.get(x, x) if isinstance(x, str) else ('all' if f == 'nodes' and x == 16 else '%g' % x) for x in xs])
    ax.set_ylim(0, 107); ax.set_yticks([0, 50, 100]); ax.set_yticklabels(['0', '50', '100'] if c == 0 else []); head(fig, .185 if c == 0 else x0 - .07, y0 + ph + .045, 'abcdefgh'[q], ttl)
hd = [mpl.lines.Line2D([], [], marker=MARK[n], color=NET[n], ms=4.3 * MS[n], lw=0, mec='white', mew=.4, label=SHORT[n]) for n in ORDER] + [mpl.lines.Line2D([], [], marker='o', color=SLATE, ms=4., lw=1.3, mec='white', mew=.4, label='Time-SLAM'), mpl.lines.Line2D([], [], marker='o', color=SLATE, mfc='white', ms=3.4, lw=.8, ls=(0, (2.2, 1.4)), label='Sequential + order'), Rectangle((0, 0), 1, 1, fc='#F5F0E6', ec='none', label='Main setting')]
fig.legend(handles=hd, loc='upper center', bbox_to_anchor=(.5, 1 - .02 / H), ncols=8, columnspacing=1.2, handlelength=1.7); [fig.text(.025 / FULL, (y_ + ph / 2) / H, 'Within 1 h (%)', rotation=90, ha='left', va='center') for y_ in (.18, 1.245)]; save(fig, 'fig_conditions')
