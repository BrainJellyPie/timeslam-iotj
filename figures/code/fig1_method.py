"""How Time-SLAM works. A drawing of the method only; all curves are illustrative shapes, none is a result."""
from figlib import *
style(); rng = np.random.default_rng(4); W, H = 7.16, 2.66; fig = plt.figure(figsize=(FULL, H * FULL / W)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
F1, F2 = BASE, 7.6                                                                           # heading and label size in pt
T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(fontsize=F2, ha='left', va='center', color=INK, zorder=20), **k})


def panel(x, y, w, h, c, n, title):
    ax.add_patch(FancyBboxPatch((x + .05, y + .05), w - .10, h - .10, boxstyle='round,pad=.05,rounding_size=.06', fc=tint(c, .055), ec=tint(c, .55), lw=.7, zorder=1))
    ax.add_patch(Circle((x + .115, y + h - .113), .074, fc='white', ec=c, lw=1., zorder=21)); T(x + .115, y + h - .116, str(n), ha='center', fontsize=F2, fontweight='bold', color=txt(c), zorder=22); T(x + .215, y + h - .114, title, fontsize=F1, family='InterFigS', color=txt(c, tint(c, .055)))


def card(x, y, w, h, c=SLATE, fc='white', lw=.5, z=3, r=.035): ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f'round,pad={r},rounding_size={r}', fc=fc, ec=tint(c, .45), lw=lw, zorder=z))


def route(pts, c, lw=1.1, r=.045, z=15, ms=6.5):
    """Orthogonal connector with rounded corners through the given points."""
    P = [np.array(p, float) for p in pts]; v = [P[0]]; k = [Path.MOVETO]
    for a, b, d in zip(P[:-2], P[1:-1], P[2:]):
        u1 = (b - a) / max(np.linalg.norm(b - a), 1e-9); u2 = (d - b) / max(np.linalg.norm(d - b), 1e-9); q = min(r, np.linalg.norm(b - a) / 2, np.linalg.norm(d - b) / 2); v += [b - u1 * q, b, b + u2 * q]; k += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    v.append(P[-1]); k.append(Path.LINETO); ax.add_patch(FancyArrowPatch(path=Path(v, k), arrowstyle='-|>,head_width=.22,head_length=.42', mutation_scale=ms, fc=c, ec=c, lw=lw, zorder=z, shrinkA=0, shrinkB=0, capstyle='round', joinstyle='round'))


def arrow(a, b, c, lw=.8, hw=.12, hl=.22, z=8): ax.annotate('', b, a, arrowprops=dict(arrowstyle=f'-|>,head_width={hw},head_length={hl}', color=c, lw=lw, shrinkA=0, shrinkB=0), zorder=z)
def strip(x, y, w, h, v, z=5, lw=.4):
    im = ax.imshow(np.atleast_2d(v), extent=(x, x + w, y, y + h), cmap=HEAT, vmin=-2., vmax=2., aspect='auto', zorder=z, interpolation='bilinear'); b = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.016', fc='none', ec='white', lw=lw, zorder=z + .1); ax.add_patch(b); im.set_clip_path(b)
def pin(x, y, c=OCHRE, s=1.):
    ax.add_patch(Polygon([(x - .030 * s, y + .050 * s), (x + .030 * s, y + .050 * s), (x, y)], fc=c, ec='none', zorder=18)); ax.add_patch(Circle((x, y + .062 * s), .034 * s, fc=c, ec='white', lw=.4, zorder=18.1)); ax.add_patch(Circle((x, y + .062 * s), .012 * s, fc='white', ec='none', zorder=18.2))
def bolt(x, y, s=.05, c=BRICK): ax.add_patch(Polygon(np.array([(.1, 1), (-.45, -.1), (-.02, -.1), (-.15, -1), (.45, .2), (.03, .2), (.3, 1)]) * s + (x, y), fc=c, ec='white', lw=.35, zorder=19))
def mini(x, y, w, h, u, v, c, lw=1., z=6, fill=None):
    u, v = np.asarray(u, float), np.asarray(v, float); X = x + (u - u.min()) / np.ptp(u) * w; Y = y + v * h; ax.plot(X, Y, color=c, lw=lw, zorder=z, solid_joinstyle='round')
    if fill: ax.fill_between(X, y, Y, color=c, alpha=fill, lw=0, zorder=z - .5)
    return X, Y


t = np.linspace(0, 10, 400); field = 1.25 * np.sin(2 * np.pi * t / 2.5 - .6) + .8 * np.sin(2 * np.pi * t / 9.2 + 1.) + .35 * np.sin(2 * np.pi * t / 1.27); field = field / np.abs(field).max() * 1.9; fnorm = (field + 2) / 4
Yt, Yb, yb, hb = 2.32, .925, .030, .695                                                     # top and bottom of the main row, bottom row
# ------------------------------------------------------------------ top band: commissioning record and its parameters
yc = 2.52; card(.05, 2.40, W - .10, .24, OCHRE, fc=tint(SAND, .55), lw=.7, z=1, r=.045); T(.12, yc, 'Commissioning record', fontsize=F1, family='InterFigS', color=txt(OCHRE, tint(SAND, .55))); T(1.455, yc, 'valid clocks', color=MUTE)
for i in range(4): strip(2.08, 2.424 + i * .049, .58, .042, np.interp(np.linspace(0, 10, 60), t, field) + rng.normal(0, .12, 60) + (i - 1.5) * .15, lw=.3)
params = [(2.90, 'node differences $\\Lambda$', SLATE), (4.06, 'field $m(h),\\,a,\\,Q$', TEAL), (5.07, 'node noise $\\varphi,\\,\\Sigma,\\,\\nu$', NAVY), (6.27, 'exponent $\\beta$', PLUM)]; route([(2.69, yc), (2.835, yc)], OCHRE, 1., ms=6)
for x, s, c in params: ax.add_patch(Circle((x - .05, yc), .022, fc=c, ec=c, lw=.8, zorder=16)); T(x, yc, s, color=txt(c, tint(SAND, .55)))

# ------------------------------------------------------------------ 1 fragmented logs
x, w = .05, 1.31; panel(x, Yb, w, Yt - Yb, SLATE, 1, 'Undated segments')
runs = [[(.0, .26), (.29, .33), (.65, .19), (.87, .13)], [(.0, .40), (.43, .17), (.63, .30)], [(.0, .15), (.18, .36), (.57, .22), (.82, .16)], [(.0, .31), (.34, .22), (.59, .34)], [(.0, .22), (.25, .29), (.57, .13), (.73, .24)]]
true0 = [[.02, .33, .72, .89], [.0, .47, .70], [.06, .27, .66, .84], [.03, .40, .66], [.0, .26, .60, .76]]; bx, bw = x + .235, w - .315; ys = [1.985 - .131 * i for i in range(5)]
def reading(a, b, n, k=40): return np.interp(np.linspace(a * 10, b * 10, k), t, field) + (n - 2) * .14
for i, r in enumerate(runs):
    T(x + .14, ys[i] + .043, '$n_%d$' % (i + 1), ha='center', color=MUTE)
    for j, (a, l) in enumerate(r):
        strip(bx + a * bw, ys[i], l * bw, .086, reading(true0[i][j], true0[i][j] + l, i))
        if j: bolt(bx + (a - .015) * bw, ys[i] + .043, .043)
for i, j in ((1, 1), (3, 0)): a, l = runs[i][j]; pin(bx + (a + l / 2) * bw, ys[i] + .046)
T(x + w / 2, 1.375, 'index $j\\;$ restarts at zero', ha='center', color=MUTE)
card(x + .08, .985, w - .16, .315, SLATE); u = np.linspace(0, 1, 60); mini(x + .14, 1.03, .43, .215, u, np.interp(3 + 3 * u, t, fnorm), NAVY, 1.05, fill=.12); bolt(x + .655, 1.145, .058); mini(x + .74, 1.03, .43, .215, u, np.interp(6.9 + 2.2 * u, t, fnorm), NAVY, 1.05, fill=.12)
for q in (x + .14, x + .74): ax.plot([q, q], [1.012, 1.275], color=BRICK, lw=.8, ls=(0, (2, 1.4)), zorder=7)

# ------------------------------------------------------------------ 2 offset likelihood volume
x, w = 1.50, 1.44; panel(x, Yb, w, Yt - Yb, NAVY, 2, 'Score all starts')
card(x + .07, 1.835, w - .14, .245, NAVY); u = np.linspace(0, 1, 70); mini(x + .12, 1.865, .38, .185, u, np.interp(2 + 4 * u, t, fnorm), NAVY, 1.); arrow((x + .55, 1.905), (x + .81, 1.905), NAVY, .9, .16, .28); wh = rng.standard_t(4, 34) * .085 + .5
for k_, v in enumerate(np.clip(wh, .08, .95)): xx = x + .86 + k_ * .0146; ax.plot([xx, xx], [1.957, 1.850 + v * .214], color=BRICK, lw=.75, zorder=7)
T(x + .68, 2.012, 'whiten', ha='center', color=MUTE)


def plane(ox, oy, w_, h_, sk, img, z):
    tr = mpl.transforms.Affine2D().from_values(w_, 0, sk, h_, ox, oy) + ax.transData; im = ax.imshow(img, extent=(0, 1, 0, 1), origin='lower', cmap=PALE, vmin=0, vmax=1, transform=tr, zorder=z, interpolation='bilinear', aspect='auto'); p = Polygon([(ox, oy), (ox + w_, oy), (ox + w_ + sk, oy + h_), (ox + sk, oy + h_)], fc='none', ec=tint(NAVY, .75), lw=.6, zorder=z + .1); ax.add_patch(p); im.set_clip_path(p)


S, Kk = np.meshgrid(np.linspace(0, 1, 160), np.linspace(0, 1, 60))
for i in range(5):
    d = S - (.12 + .76 * Kk) - .015 * np.sin(5 * Kk + i); img = np.exp(-(d / .035) ** 2) + sum(.55 * np.exp(-(abs(k) * .5)) * np.exp(-((d - k * .13) / .028) ** 2) for k in (-3, -2, -1, 1, 2, 3)); plane(x + .235 + .043 * (4 - i), 1.318 + .056 * (4 - i), .785, .235, .12, np.clip(img, 0, 1), 5 + i * .3)
T(x + .65, 1.247, 'start time $s$', ha='center', color=MUTE); T(x + .160, 1.510, 'segment $k$', ha='center', rotation=60, color=MUTE); T(x + 1.312, 1.440, 'node $n$', ha='center', rotation=55, color=MUTE)
card(x + .07, .985, w - .14, .185, NAVY, fc='#F5F8FB'); T(x + w / 2, 1.075, '$\\ell(s)=\\Sigma_{\\,j}\\;\\log\\,t_\\nu(\\tilde{y}_j-\\tilde{f}_{s+j}\\,)$', ha='center')

# ------------------------------------------------------------------ 3 semi-Markov decoder
x, w = 3.07, 1.51; panel(x, Yb, w, Yt - Yb, BRICK, 3, 'Apply the order'); gx = np.linspace(x + .27, x + w - .12, 11); gy = [2.010, 1.845, 1.680, 1.515]; mode = [1.2, 3.8, 6.2, 9.0]; sd = [.75, 1.0, .85, .6]; best = [1, 4, 6, 9]; Ls = [2, 2, 2, 0]
ax.add_patch(FancyBboxPatch((x + .20, 1.445), w - .27, .635, boxstyle='round,pad=0,rounding_size=.035', fc='white', ec=tint(BRICK, .4), lw=.5, zorder=2))
for k_ in range(4):
    T(x + .115, gy[k_], '$k_%d$' % (k_ + 1), ha='center', color=MUTE); pr = np.exp(-.5 * ((np.arange(11) - mode[k_]) / sd[k_]) ** 2)
    if k_ < 3:
        for a in range(11):
            for b in range(a + Ls[k_], min(11, a + Ls[k_] + 4)): q = pr[a] * np.exp(-.5 * ((b - mode[k_ + 1]) / sd[k_ + 1]) ** 2); ax.plot([gx[a], gx[b]], [gy[k_], gy[k_ + 1]], color=NAVY if (a + b) % 2 else BRICK, lw=.3 + 1.1 * q, alpha=.10 + .55 * q, zorder=3)
    for a in range(11): ax.add_patch(Circle((gx[a], gy[k_]), .016 + .034 * pr[a], fc=tint(BRICK, .10 + .62 * pr[a]), ec=tint(BRICK, .8), lw=.5, zorder=6))
ax.plot([gx[b] for b in best], gy, color=OCHRE, lw=1.8, zorder=5, solid_joinstyle='round', solid_capstyle='round')
T(x + .64, 1.380, 'forward', ha='right', color=NAVY); T(x + .735, 1.380, '+', ha='center', color=MUTE); T(x + .83, 1.380, 'backward', color=txt(BRICK, tint(BRICK, .055)))
T(x + .39, 1.262, 'gaps', ha='center', color=MUTE); T(x + 1.10, 1.268, '$\\gamma_{nk}(s)$', ha='center'); arrow((x + .90, 1.262), (x + .63, 1.262), BRICK, .9, .13, .25)          # the law of the gaps is learned from the boots placed so far
card(x + .07, .985, .64, .205, BRICK); u = np.linspace(0, 1, 80)
for r_, c, a in ((14, BRICK, .8), (5, OCHRE, .62), (1.6, NAVY, .42)): mini(x + .11, 1.008, .56, .185, u, a * np.exp(-r_ * u), c, .95)
card(x + .78, .985, .66, .205, BRICK)
for c, m_, s_, a in ((BRICK, .33, .055, .85), (NAVY, .62, .10, .55)): mini(x + .82, 1.008, .58, .180, u, a * np.exp(-.5 * ((u - m_) / s_) ** 2), c, .95, fill=.18)

# ------------------------------------------------------------------ 4 leave-one-node-out field smoother
x, w = 4.68, 1.30; panel(x, Yb, w, Yt - Yb, TEAL, 4, 'Estimate the field')
card(x + .07, 1.715, w - .14, .365, TEAL); u = np.linspace(0, 10, 400); X = x + .11 + u / 10 * (w - .22); Y = 1.762 + fnorm * .245; band = .018 + .04 * np.exp(-.5 * ((u - 5.6) / .75) ** 2) + .024 * np.exp(-.5 * ((u - 9.6) / .6) ** 2)
ax.fill_between(X, Y - band, Y + band, color=tint(TEAL, .30), lw=0, zorder=4); ax.plot(X, Y, color=TEAL, lw=1.3, zorder=6)
for a, b, o, c in ((.2, 2.1, .024, NAVY), (1.5, 3.9, -.022, BRICK), (3.2, 4.9, .021, OCHRE), (6.3, 8.4, .022, NAVY), (7.4, 9.1, -.024, PLUM)): m_ = (u >= a) & (u <= b); ax.plot(X[m_], Y[m_] + o, color=c, lw=.85, zorder=7)
ns = [(x + .215 + i * .290, 1.575) for i in range(4)]                                       # state-space chain
for i, (a, b) in enumerate(ns):
    ax.add_patch(FancyBboxPatch((a - .112, b - .066), .224, .132, boxstyle='round,pad=0,rounding_size=.05', fc='white', ec=TEAL, lw=.9, zorder=8)); T(a, b + .008, ['$x_{t-1}$', '$x_t$', '$x_{t+1}$', '$\\cdots$'][i], ha='center', zorder=9)
    if i < 3: arrow((a + .112, b), (ns[i + 1][0] - .110, b), TEAL, .9, .11, .15)
    ax.plot([a, a], [b + .069, 1.712], color=tint(TEAL, .7), lw=.7, ls=(0, (1.5, 1.2)), zorder=4)
T(x + w / 2, 1.413, 'leave one node out', ha='center', color=MUTE)
for m_ in range(3):                                                                         # maps without node n
    cx, cy = x + .245 + m_ * .405, 1.158; ax.add_patch(Circle((cx, cy), .172, fc='white', ec=tint(TEAL, .5), lw=.55, zorder=3))
    for q in range(5): an = np.pi / 2 - 2 * np.pi * q / 5; px, py = cx + .110 * np.cos(an), cy + .110 * np.sin(an); out = q == m_; ax.plot([cx, px], [cy, py], color=tint(BRICK if out else TEAL, .5), lw=.7, ls=(0, (1.4, 1.2)) if out else '-', zorder=4); ax.add_patch(Circle((px, py), .033, fc='white' if out else tint(TEAL, .45), ec=BRICK if out else TEAL, lw=.8, zorder=6))
    ax.add_patch(Circle((cx, cy), .029, fc=OCHRE, ec='white', lw=.5, zorder=7))

# ------------------------------------------------------------------ 5 outputs
x, w = 6.12, .94; panel(x, Yb, w, Yt - Yb, PLUM, 5, 'Outputs'); bx2, bw2 = x + .07, w - .14; yo = [2.008 - .083 * i for i in range(5)]
for i, r in enumerate(runs):
    for j, (a, l) in enumerate(r): strip(bx2 + true0[i][j] * bw2, yo[i], l * bw2 * .985, .070, reading(true0[i][j], true0[i][j] + l, i), lw=.3)
arrow((x + .07, 1.638), (x + w - .07, 1.638), MUTE, .7); T(x + w / 2, 1.575, 'calendar time', ha='center', color=MUTE)
card(x + .05, 1.290, w - .10, .225, PLUM); u = np.linspace(0, 1, 90); mini(x + .09, 1.338, w - .18, .150, u, np.exp(-.5 * ((u - .47) / .10) ** 2), PLUM, 1.05, fill=.2); ax.plot([x + .32, x + .575], [1.316, 1.316], color=OCHRE, lw=1.7, zorder=8, solid_capstyle='butt')
T(x + w / 2, 1.228, 'start, confidence', ha='center', color=MUTE)
card(x + .05, .985, w - .10, .180, PLUM); X2 = x + .09 + np.linspace(0, 1, 400) * (w - .18); Y2 = 1.010 + fnorm * .130; ax.fill_between(X2, Y2 - .016, Y2 + .016, color=tint(TEAL, .3), lw=0, zorder=5); ax.plot(X2, Y2, color=TEAL, lw=1.1, zorder=6)

# ------------------------------------------------------------------ bottom row
x6, w6 = .05, 1.31; panel(x6, yb, w6, hb, TEAL, 6, 'Node response'); cx, cy, R = x6 + .30, .290, .200; ax.add_patch(Circle((cx, cy), R, fc='white', ec=tint(TEAL, .6), lw=.65, zorder=3)); th = np.linspace(0, 2 * np.pi, 200)
for r_ in (.085, .140): ax.add_patch(Circle((cx, cy), r_, fc='none', ec=HAIR, lw=.4, zorder=3.1))
for c, am, ph, b in ((BRICK, .042, .6, .125), (NAVY, .030, 2.4, .098), (OCHRE, .024, 4.2, .153)): r_ = b + am * np.cos(th - ph) + .013 * np.cos(2 * th); ax.plot(cx + r_ * np.sin(th), cy + r_ * np.cos(th), color=c, lw=.95, zorder=5)
for h_ in range(8): an = h_ * np.pi / 4; ax.plot([cx + (R - .024) * np.sin(an), cx + R * np.sin(an)], [cy + (R - .024) * np.cos(an), cy + R * np.cos(an)], color=TEAL, lw=.7, zorder=4)
for q, s_ in enumerate(('bias', 'daily cycle')): T(x6 + .60, .440 - .125 * q, s_, color=MUTE)
T(x6 + .60, .178, '$\\Theta_n^{\\!\\top} b_t$', fontsize=8)

x7, w7 = 1.50, 1.44; panel(x7, yb, w7, hb, OCHRE, 7, 'Confident segments'); card(x7 + .07, .095, w7 - .14, .405, OCHRE); v = np.array([.93, .55, .82, .30, .97, .62, .88, .42, .74, .95, .25, .86]); xb = x7 + .125 + np.arange(12) * .0995
for a, b in zip(xb, v): ok = b > .7; ax.add_patch(FancyBboxPatch((a, .122), .068, b * .335, boxstyle='round,pad=0,rounding_size=.012', fc=tint(TEAL if ok else SLATE, .42 if ok else .17), ec=TEAL if ok else tint(SLATE, .6), lw=.55, zorder=5))
ax.plot([x7 + .09, x7 + w7 - .09], [.122 + .7 * .335] * 2, color=BRICK, lw=1., ls=(0, (3, 1.6)), zorder=7)

x8, w8 = 3.08, 2.14; panel(x8, yb, w8, hb, NAVY, 8, 'Candidate maps, best one kept'); cw, cg = .625, .045
for q, (nm_, c) in enumerate((('anchors', TEAL), ('one segment', NAVY), ('everywhere', PLUM))):     # growth patterns: time runs right, iterations run up
    ox = x8 + .085 + q * (cw + cg); card(ox, .236, cw, .268, c, lw=.5 if q else 1.2); r_ = np.random.default_rng(q + 2)
    for it in range(5):
        yy = .257 + it * .046; segs = [(.30 - .0625 * it, .36 + .0625 * it), (.80 - .0455 * it, .84 + .0455 * it)] if q == 0 else [(.52 - .105 * it, .60 + .09 * it)] if q == 1 else [(c_, c_ + .035 + .022 * it) for c_ in np.sort(r_.uniform(.02, .84, 2 + 2 * it))]
        for a, b in segs: a, b = max(a, .02), min(b, .98); ax.add_patch(Rectangle((ox + .03 + a * (cw - .06), yy), (b - a) * (cw - .06), .035, fc=tint(c, .18 + .10 * it), ec='none', zorder=5))
    if q == 0: pin(ox + .03 + .33 * (cw - .06), .250, s=.78); pin(ox + .03 + .82 * (cw - .06), .250, s=.78)
    T(ox + cw / 2, .172, nm_, ha='center', color=txt(c, tint(NAVY, .055))); ax.add_patch(Rectangle((ox + .07, .078), cw - .14, .030, fc=tint(SLATE, .13), ec='none', zorder=5)); ax.add_patch(Rectangle((ox + .07, .078), (cw - .14) * [.92, .66, .48][q], .030, fc=tint(c, .55), ec='none', zorder=6))

x9, w9 = 5.36, 1.70; panel(x9, yb, w9, hb, PLUM, 9, 'Fit to the anchors'); card(x9 + .07, .095, .76, .405, PLUM); u = np.linspace(0, 1, 120)
for q, (o, c) in enumerate(((0, SLATE), (.13, TEAL))): mini(x9 + .12 + o * .74, .140 + .175 * (1 - q), .52, .135, u, np.interp(1.5 + 5 * u, t, fnorm), c, 1.05)
for d in (.07, .225, .38): arrow((x9 + .12 + d, .340), (x9 + .12 + d + .096, .285), OCHRE, .8, .10, .18)
pin(x9 + .12 + .096 + .405, .232, s=.82); card(x9 + .87, .095, .76, .405, PLUM)
for s_, c, a in ((.045, SLATE, .95), (.12, PLUM, .58)): mini(x9 + .91, .122, .68, .345, u, a * np.exp(-.5 * ((u - .30) / s_) ** 2), c, 1.05, fill=.14)
T(x9 + 1.42, .405, '$\\beta\\,\\ell(s)$', ha='center', fontsize=8, color=txt(PLUM))

# ------------------------------------------------------------------ connections
my = 1.70; route([(1.36, my), (1.500, my)], SLATE, 1.6, ms=7.5); route([(2.94, my), (3.070, my)], NAVY, 1.6, ms=7.5); route([(5.98, my), (6.120, my)], TEAL, 1.6, ms=7.5)
pm = [x_ - .05 for x_, _, _ in params]; ty = Yt + .003; t1, t2 = 2.386, 2.366
route([(pm[1], yc), (pm[1], t1), (5.52, t1), (5.52, ty)], TEAL, .9, z=14, ms=6); route([(pm[2], yc), (pm[2], t2), (2.60, t2), (2.60, ty)], NAVY, .9, z=14, ms=6)
route([(pm[0], yc), (pm[0], t1), (1.432, t1), (1.432, .33), (1.362, .33)], SLATE, .9, z=12, ms=6); route([(pm[3], yc), (pm[3], t1), (7.112, t1), (7.112, .33), (7.062, .33)], PLUM, .9, z=14, ms=6)
yu, yd = Yb - .003, yb + hb + .003; tr = [.768, .803, .838, .877]                            # four tracks between the rows
route([(4.42, yu), (4.42, tr[2]), (2.40, tr[2]), (2.40, yd)], BRICK, 1.2, ms=6.5)              # posterior -> gate
route([(2.94, .47), (3.01, .47), (3.01, tr[0]), (4.92, tr[0]), (4.92, yu)], OCHRE, 1.2, ms=6.5)  # keyframes -> smoother
route([(5.72, yu), (5.72, tr[3]), (1.92, tr[3]), (1.92, yu)], TEAL, 1.6, ms=7)                 # map -> likelihood
route([(5.30, yu), (5.30, tr[1]), (.62, tr[1]), (.62, yd)], tint(TEAL, .85), 1., ms=6); route([(1.10, yd), (1.10, tr[2]), (1.68, tr[2]), (1.68, yu)], tint(TEAL, .85), 1., ms=6)
ax.plot([3.62] * 2, [yu - .01, yd + .045], color='white', lw=3, zorder=15.5); route([(3.62, yu), (3.62, yd)], NAVY, 1.2, ms=6, z=16)                              # evidence of each map
route([(5.22, .30), (5.360, .30)], NAVY, 1.5, ms=7.5); route([(6.60, yd), (6.60, yu)], PLUM, 1.5, ms=7.5)
save(fig, 'fig_method')
