"""Shared look of the figures. Every figure is drawn at the width at which it is placed: 43 pc = 7.14 in, the text width of IEEEtran journals.
Each script reads the result files in results_ts and writes its PDF into the folder figures."""
import os, glob, json, numpy as np, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb, to_hex
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon, PathPatch
from matplotlib.path import Path
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); DATA = os.path.dirname(ROOT) + '/results_ts/'
for p in glob.glob(HERE + '/fonts/InterFig-*.ttf'): fm.fontManager.addfont(p)
FULL = 7.14                                                                       # text width in inches (516 pt)
NAVY, BRICK, OCHRE, TEAL, SLATE, SAND, PLUM = '#24466E', '#A8433F', '#B67B1C', '#2B7C76', '#5F6B78', '#F0E8D9', '#71507F'
INK, MUTE, HAIR = '#1C2430', '#525C68', '#CDD2D9'
ORDER = ['Freiburg', 'Novi Sad', 'Beijing AQ', 'Brussels', 'Lausanne']; SHORT = {n: n.replace(' AQ', '') for n in ORDER}
NET = dict(zip(ORDER, (NAVY, TEAL, BRICK, OCHRE, PLUM)))                           # one colour, one mark and one dash pattern per network in all figures
MARK = dict(zip(ORDER, 'oDs^v')); MS = dict(zip(ORDER, (1., .84, .90, 1.12, 1.12)))
DASH = dict(zip(ORDER, ('-', (0, (4.2, 1.2)), (0, (6, 1.1, 1.3, 1.1)), (0, (1.5, .9)), (0, (3, .9, 1, .9, 1, .9)))))
HEAT = LSC.from_list('heat', ['#DCE6F0', '#BCD0E1', '#EFEADD', '#EDD3A8', '#DDA47A', '#C67765'])
PALE = LSC.from_list('pale', ['#FBFAF7', '#E9EEF3', '#C9D7E5', '#9DB7D0', '#7C9DBE'])
BASE, SMALL, LETTER = 8.4, 7.7, 9.


def style(base=BASE, small=SMALL):
    mpl.rcParams.update({'font.family': 'InterFig', 'font.size': base, 'axes.titlesize': base, 'axes.labelsize': base, 'xtick.labelsize': small, 'ytick.labelsize': small, 'legend.fontsize': small, 'axes.linewidth': .65, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': .65, 'ytick.major.width': .65, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.minor.size': 1.3, 'ytick.minor.size': 1.3, 'xtick.minor.width': .45, 'ytick.minor.width': .45, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': 1.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.handlelength': 1.1, 'legend.handletextpad': .35, 'legend.columnspacing': .9, 'legend.borderaxespad': 0., 'legend.labelspacing': .25, 'legend.borderpad': 0., 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400,
        'mathtext.fontset': 'custom', 'mathtext.rm': 'InterFig', 'mathtext.it': 'InterFig:italic', 'mathtext.bf': 'InterFig:bold', 'mathtext.fallback': 'stixsans', 'axes.unicode_minus': True})


def canvas(H): fig = plt.figure(figsize=(FULL, H)); return fig, lambda x, y, w, h, **k: fig.add_axes([x / FULL, y / H, w / FULL, h / H], **k)
def rows(g): return [json.loads(l) for f in sorted(glob.glob(DATA + g)) for l in open(f)]
def tint(c, a): return tuple(1 - (1 - np.array(to_rgb(c))) * a)
def shade(c, a): return tuple(np.array(to_rgb(c)) * a)
def lum(c): v = np.array(to_rgb(c)); v = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); return float(v @ [.2126, .7152, .0722])
def contrast(a, b): p, q = sorted((lum(a), lum(b)), reverse=True); return (p + .05) / (q + .05)


def txt(c, bg='white'):
    """The same hue, dark enough for text."""
    a = 1.
    while contrast(shade(c, a), bg) < 4.9 and a > .2: a -= .02
    return shade(c, a)


def head(fig, x, y, l, title, color=INK, gap=.128):
    """Panel letter and short title on one baseline, positions in inches."""
    W, H = fig.get_size_inches(); fig.text(x / W, y / H, l, fontsize=LETTER, fontweight='bold', ha='left', va='baseline'); fig.text((x + gap) / W, y / H, title, fontsize=BASE, family='InterFigM', ha='left', va='baseline', color=color)


def grad_fill(ax, x, y, c, y0=0., top=.50, bottom=.03, z=1):
    x, y = np.asarray(x, float), np.asarray(y, float); im = np.empty((64, 1, 4)); im[..., :3] = to_rgb(c); im[..., 3] = np.linspace(bottom, top, 64)[:, None]
    o = ax.imshow(im, extent=(x.min(), x.max(), y0, y.max()), origin='lower', aspect='auto', zorder=z, interpolation='bilinear'); v = np.vstack([[x[0], y0], np.c_[x, y], [x[-1], y0], [x[0], y0]]); p = PathPatch(Path(v), fc='none', ec='none', transform=ax.transData); ax.add_patch(p); o.set_clip_path(p)


def grad_box(ax, x0, x1, y0, y1, c, a0=.42, a1=.20, z=3, lw=.5, horizontal=False):
    im = np.array([[tint(c, k)] for k in np.linspace(a1, a0, 32)]); im = im.transpose(1, 0, 2) if horizontal else im
    ax.imshow(im, extent=(x0, x1, y0, y1), origin='lower', aspect='auto', zorder=z, interpolation='bilinear'); ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc='none', ec=shade(c, .92), lw=lw, zorder=z + .1))


def pscale(ax, c=.5):
    """Axis for percentages near 100: equal steps in the logarithm of the remaining error (100 - p + c)."""
    ax.set_yscale('function', functions=(lambda p: -np.log10(np.maximum(100 - np.asarray(p, float) + c, 1e-3)), lambda v: 100 - (10 ** (-np.asarray(v, float)) - c))); ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())


def save(fig, name):
    W, H = fig.get_size_inches(); fig.savefig(f'{ROOT}/{name}.pdf', facecolor='white'); png = os.environ.get('FIG_PNG')
    if png: fig.savefig(f'{png}/{name}.png', dpi=400, facecolor='white')
    print(f'{name}: {W:.2f} x {H:.2f} in ({W * 25.4:.1f} x {H * 25.4:.1f} mm), {W / H * 9:.1f}:9')
    if os.environ.get('FIG_CHECK'): check(fig)


def check(fig, lo=7.5, hi=10., dpi=400):
    """Text that overlaps text, leaves the page, has a wrong size, has too little contrast, or lies on lines and marks."""
    fig.set_dpi(dpi); fig.canvas.draw(); r = fig.canvas.get_renderer(); full = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.; bb = fig.bbox; T = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip() or (t.axes is not None and not t.axes.get_visible()): continue
        b = t.get_window_extent(r)
        if b.width < 1 or b.x1 < bb.x0 or b.x0 > bb.x1: continue
        T.append((t, t.get_text().replace('\n', ' / ')[:30], b))
    # tick labels beyond the limits of an axis are not drawn
    hid = set()
    for a in fig.axes:
        for ax_, lim in ((a.xaxis, a.get_xlim()), (a.yaxis, a.get_ylim())):
            for tk in ax_.get_major_ticks():
                if not (min(lim) - 1e-9 <= tk.get_loc() <= max(lim) + 1e-9): hid |= {id(tk.label1), id(tk.label2)}
    T = [q for q in T if id(q[0]) not in hid]; vis = [q[0] for q in T]; [t.set_visible(False) for t in vis]; fig.canvas.draw(); bare = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.; [t.set_visible(True) for t in vis]; bad = []; Hp = bare.shape[0]
    for t, n, b in T:
        s = t.get_fontsize()
        if s < lo - .01 or s > hi + .01: bad.append(f'size {s:.1f}: {n}')
        if b.x0 < bb.x0 - .5 or b.x1 > bb.x1 + .5 or b.y0 < bb.y0 - .5 or b.y1 > bb.y1 + .5: bad.append(f'outside: {n}')
        x0, x1, y0, y1 = int(max(b.x0, 0)), int(b.x1) + 1, int(max(Hp - b.y1, 0)), int(Hp - b.y0) + 1; q = bare[y0:y1, x0:x1].reshape(-1, 3)
        if not len(q): continue
        ink = np.abs(full[y0:y1, x0:x1] - bare[y0:y1, x0:x1]).max(-1).reshape(-1) > .25; m = np.median(q, 0); under = q[ink] if ink.any() else q
        c = min(contrast(t.get_color(), m), contrast(t.get_color(), np.median(under, 0)))
        if c < 4.5: bad.append(f'contrast {c:.1f}: {n}')
        on = (np.abs(q - m).max(1) > .22).mean()
        if on > .03: bad.append(f'on marks {100 * on:.0f} %: {n}')
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            a, b = T[i][2], T[j][2]; w = min(a.x1, b.x1) - max(a.x0, b.x0); h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > .008 * dpi and h > .012 * dpi: bad.append(f'overlap: {T[i][1]} | {T[j][1]}')
    print('   check:', 'clean' if not bad else ''); [print('     ', b) for b in sorted(set(bad))[:40]]
