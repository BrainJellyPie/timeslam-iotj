"""One segment as an example: its readings, its score against two maps, and its probability with the order of the segments."""
from figlib import *
style(); H = 2.42; fig, I = canvas(H); d = np.load(DATA + 'final/fig_example.npz'); T, L, tr, al, lo, hi = [int(d[k]) for k in ('T', 'L', 'true', 'alone', 'lo', 'hi')]; day = np.arange(T) / 24; yt = 2.27
a = I(.42, .36, 1.72, 1.80); h = np.arange(L); a.plot(h, d['pred'][al:al + L], color=BRICK, lw=1.3, ls=(0, (4, 1.4)), zorder=3, label='Map, day %d' % (al // 24 + 1)); a.plot(h, d['pred'][tr:tr + L], color=TEAL, lw=1.7, zorder=4, label='Map, day %d' % (tr // 24 + 1)); a.scatter(h, d['y'], s=11, color=INK, ec='white', lw=.35, zorder=5, label='Readings')
a.set_xlim(-.6, L - .4); a.set_xticks([0, 6, 12, 18]); a.set_xlabel('Hours after the start'); a.set_ylabel('Temperature (°C)', labelpad=1); lo_, hi_ = a.get_ylim(); a.set_ylim(lo_, hi_ + .42 * (hi_ - lo_)); a.set_yticks([5, 10, 15]); a.legend(loc='upper left', bbox_to_anchor=(.01, 1.03), handlelength=1.6, labelspacing=.12, borderaxespad=.1); head(fig, .04, yt, 'a', 'One segment, two candidate days')
x0, w = 2.98, 4.10; hs = [.40, .40, .40]; ys = [1.755, 1.055, .36]
def base(ax, last):
    ax.set_xlim(0, T / 24); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels([0, 10, 20, 30, 40] if last else []); ax.axvspan(lo / 24, (hi - L) / 24, color='#F5F0E6', lw=0, zorder=0)
for q, (k, c) in enumerate((('score_anchor', SLATE), ('score_map', NAVY))):
    ax = I(x0, ys[q], w, hs[q]); s = d[k]; s = s - np.nanmax(s); ax.fill_between(day, -130, np.clip(s, -130, 0), color=tint(c, .30), lw=0, zorder=2); ax.plot(day, np.clip(s, -130, 0), color=c, lw=.7, zorder=3); ax.set_ylim(-130, 12); ax.set_yticks([-100, 0]); ax.set_ylabel('Score', labelpad=1); base(ax, False)
    ax.plot([tr / 24], [s[tr]], marker='o', ms=4.2, color=TEAL, mec='white', mew=.5, zorder=6); ax.plot([al / 24], [s[al]], marker='X', ms=4.8, color=BRICK, mec='white', mew=.5, zorder=6)
c = I(x0, ys[2], w, hs[2]); base(c, True)
for s_, v, m, col, f in ((al, d['p_alone'], 'X', BRICK, 0), (tr, d['p_alone'], 'o', TEAL, 0)): p = v[s_ - 1:s_ + 2].sum(); c.plot([s_ / 24] * 2, [0, p], color=col, lw=2.2, alpha=.45, zorder=3, solid_capstyle='butt'); c.plot([s_ / 24], [p], marker='o', ms=4.4, color='white', mec=col, mew=1.1, zorder=5)
p = d['p_order'][tr - 1:tr + 2].sum(); c.plot([tr / 24] * 2, [0, p], color=TEAL, lw=1.3, zorder=2); c.plot([tr / 24], [p], marker='o', ms=4.4, color=TEAL, mec='white', mew=.5, zorder=6); c.set_ylim(0, 1.18); c.set_yticks([0, 1]); c.set_xlabel('Start of the segment (day)')
for y_, l_, s_ in ((yt, 'b', 'Score against a map from the only anchor'), (ys[1] + hs[1] + .115, 'c', 'Score against the map of the whole network'), (ys[2] + hs[2] + .115, 'd', 'Probability from the score alone (open) and with the order (filled)')): head(fig, 2.46, y_, l_, s_)
print('range of the score, map from the anchor', np.nanmin(d['score_anchor'] - np.nanmax(d['score_anchor'])).round(1)); save(fig, 'fig_example')
