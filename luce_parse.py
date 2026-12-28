"""Parse the LUCE deployment (SensorScope, Zenodo 2654726): 97 stations, 30 s sampling, sequence numbers that restart at a reboot."""
import os, glob, re, pickle, time, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache/')
N = ['ep', 'seq', 'Ta', 'Ts', 'Sol', 'RH', 'W']

def load(p):
    d = pd.read_csv(p, sep=r'\s+', header=None, usecols=[7, 8, 9, 10, 11, 12, 16], engine='c', na_values='NaN', on_bad_lines='skip')
    d.columns = N
    d = d.dropna(subset=['ep', 'seq'])
    d = d.astype({'ep': 'int64', 'seq': 'int64', 'Ta': 'float32', 'Ts': 'float32', 'Sol': 'float32', 'RH': 'float32', 'W': 'float32'})
    return int(re.findall(r'-(\d+)\.txt', p)[0]), d

if __name__ == '__main__':
    t = time.time(); ps = [p for p in glob.glob(C + 'data/ss/luce/*.txt') if 'def' not in p]
    with ProcessPoolExecutor(2) as ex: out = dict(ex.map(load, ps))
    pickle.dump(out, open(C + 'luce_raw.pkl', 'wb')); rows = []
    for k, d in out.items():
        ep, s = d.ep.values, d.seq.values; ds, de = np.diff(s), np.diff(ep)
        rows.append(dict(id=k, n=len(d), t0=pd.to_datetime(ep[0], unit='s'), t1=pd.to_datetime(ep[-1], unit='s'), back=int((de < 0).sum()), drops=int((ds < 0).sum()),
                         wrap=int(((ds < 0) & (s[:-1] > 65000) & (s[1:] < 600)).sum()), dt=np.median(de), mx=s.max()))
    r = pd.DataFrame(rows).sort_values('id'); r.to_csv(C + 'luce_summary.csv', index=False)
    print(r.to_string()); print(len(out), sum(len(v) for v in out.values()), round(time.time() - t))
