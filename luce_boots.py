"""Split every LUCE station into real boot periods.
A boot is found from the restart of the packet sequence number. Inside one boot the sample time is boot time + sequence number x sampling interval;
packets that leave this line by more than 3 min (late forwarding) are dropped. A wrap of the 16-bit counter is not a boot."""
import os, pickle, numpy as np, pandas as pd
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache/')
L = pickle.load(open(C + 'luce_raw.pkl', 'rb')); boots = []; series = {}
for k, d in sorted(L.items()):
    d = d.sort_values('ep', kind='stable'); ep, s = d.ep.values.astype(float), d.seq.values.astype(float)
    ds, de = np.diff(s), np.diff(ep); ok = (ds > 0) & (ds < 20) & (de > 0); dt = np.median(de[ok] / ds[ok])
    if len(d) < 5000: continue
    dt = float(np.median((de[ok] / ds[ok])[np.abs(de[ok] / ds[ok] - dt) < 2])) if ok.any() else dt
    # exact interval: slope inside long monotone stretches
    br = np.where((ds < 0) | (de > 3600))[0]; st = np.r_[0, br + 1]; en = np.r_[br, len(s) - 1]; m = np.argsort(st - en)[:5]
    sl = [np.polyfit(s[a:b + 1], ep[a:b + 1], 1)[0] for a, b in zip(st[m], en[m]) if b - a > 200]
    if sl: dt = float(np.median(sl))
    lab = np.full(len(s), -1); cur = 0; off = 0.0; b0 = ep[0] - s[0] * dt; last = ep[0]; lab[0] = 0; u = np.zeros(len(s)); u[0] = s[0]; start = [b0]; first_seen = [s[0]]
    for i in range(1, len(s)):
        q = s[i] + off; b = ep[i] - q * dt
        tol = 180 + 2e-3 * abs(q) * dt
        if abs(b - b0) < tol: lab[i] = cur; u[i] = q; last = ep[i]; continue
        bw = ep[i] - (q + 65536) * dt                      # counter wrap
        if abs(bw - b0) < 180 + 2e-3 * (q + 65536) * dt: off += 65536; lab[i] = cur; u[i] = q + 65536; last = ep[i]; continue
        bn = ep[i] - s[i] * dt                               # restart: the new boot must begin after the last sample of the old one
        if s[i] < 3000 and bn > last - 120:
            cur += 1; off = 0.0; b0 = bn; lab[i] = cur; u[i] = s[i]; last = ep[i]; start.append(bn); first_seen.append(s[i]); continue
    d = d.assign(boot=lab, idx=u); g = d[d.boot >= 0].groupby('boot');
    r = g.ep.agg(['min', 'max', 'size']).reset_index(); r['start'] = np.array(start)[r.boot.values]; r['first_seq'] = np.array(first_seen)[r.boot.values]; r['id'] = k; r['dt'] = dt; boots.append(r)
    series[k] = d[d.boot >= 0][['ep', 'boot', 'idx', 'Ta', 'Ts', 'RH', 'Sol']]
    print(k, 'dt %.2f' % dt, 'kept %.3f' % (lab >= 0).mean(), 'boots', cur + 1, 'median up h %.1f' % np.median((r['max'] - r.start) / 3600))
B = pd.concat(boots); B['up_h'] = (B['max'] - B.start) / 3600; B['down_h'] = (B.groupby('id').start.shift(-1) - B['max']) / 3600
B.to_csv(C + 'luce_boots.csv', index=False); pickle.dump(series, open(C + 'luce_series.pkl', 'wb'))
np.savez(C + 'luce_series.npz', **{f'{k}_{c}': series[k][c].values.astype('f8' if c in ('ep', 'idx') else 'f4') for k in series for c in ('ep', 'boot', 'idx', 'Ta', 'RH')})       # the same readings for the tests with real reboots
q = B[B['size'] >= 20]; print('stations', B.id.nunique(), 'boots', len(B), 'with>=20 samples', len(q)); print(q[['up_h', 'down_h']].describe(percentiles=[.05, .1, .25, .5, .75, .9, .95]).round(2).to_string())
