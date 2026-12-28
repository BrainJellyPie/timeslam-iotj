"""Kernels of Time-SLAM (kern.cpp): the two versions of the passes over the segments, the smoother against a dense solve, the scores against a direct formula."""
import numpy as np, time, pickle
from core import *
from core import K_, _p
r=np.random.default_rng(0); K,T=25,1080; sc=r.normal(size=(K,T))*8; Ls=i32(r.integers(6,60,K)); lw,lr=gap_law(24,GAP_W)
for nm in ('fwdbwd','fwdbwd_fast'):
    p=np.zeros((K,T)); t=time.time(); Z=getattr(K_,nm)(K,T,_p(f64(sc)),_p(Ls),6,_p(f64(lw)),_p(f64(lr)),_p(p)); print(nm,Z,round((time.time()-t)*1e3,1),'ms', np.exp(p).sum(1)[:3], p.max())
    if nm=='fwdbwd': p0=p
print('max diff', np.abs(np.exp(p)-np.exp(p0)).max())
# brute force check of the smoother against a dense solve
C=2; T=40; hy=dict(a=np.array([.95,.9]),Q=np.array([[.1,.03],[.03,.2]]),P0=np.array([1.,1.]),phi=np.array([.7,.5])); J=np.zeros((T,C,C)); h=np.zeros((T,C)); JL=np.zeros((T,C,C)); hL=np.zeros((T,C))
for t in range(5,30): A=r.normal(size=(2,2)); J[t]=A@A.T; h[t]=r.normal(size=2)
JL[7]=np.eye(2)*.5; hL[7]=1
mu,P,V=np.zeros((T,C)),np.zeros((T,C,C)),np.zeros((T,C,C)); K_.smooth(C,T,_p(f64(hy['a'])),_p(f64(np.linalg.inv(hy['Q']))),_p(f64(np.diag(1/hy['P0']))),_p(f64(hy['phi'])),_p(f64(J)),_p(f64(h)),_p(f64(JL)),_p(f64(hL)),_p(mu),_p(P),_p(V))
D=np.zeros((T*C,T*C)); e=np.zeros(T*C); D[:C,:C]+=np.diag(1/hy['P0'])
for t in range(1,T):
    G=np.zeros((C,T*C)); G[:,t*C:t*C+C]=np.eye(C); G[:,(t-1)*C:t*C]=-np.diag(hy['a']); D+=G.T@np.linalg.inv(hy['Q'])@G
    G[:,(t-1)*C:t*C]=-np.diag(hy['phi']); D+=G.T@J[t]@G; e+=G.T@h[t]
D[7*C:8*C,7*C:8*C]+=JL[7]; e[7*C:8*C]+=hL[7]; S=np.linalg.inv(D); m=S@e
G=np.zeros((C,T*C)); G[:,12*C:13*C]=np.eye(C); G[:,11*C:12*C]=-np.diag(hy['phi'])
print('smoother mean err',np.abs(m.reshape(T,C)-mu).max(),'cov err',max(np.abs(S[t*C:t*C+C,t*C:t*C+C]-P[t]).max() for t in range(T)),'V err',np.abs(G@S@G.T-V[12]).max())
# score check against a direct formula
nets=pickle.load(open('.cache/nets.pkl','rb')); segs,T,N,h0,hy,Z,P=build(nets['Beijing AQ'],24*60,20,28,0,6); pb=Problem(segs,T,N,h0,hy); hn=np.zeros((T,4)); vw=pb.view(*pb.field(*[np.zeros((T,4,4)),np.zeros((T,4)),np.zeros((T,4,4)),np.zeros((T,4))]),hn); i=3; q=segs[i]; o=pb.score(i,vw)
p,pt,M,ld,lv=vw; yt,pat,l0,y0=pb.w[i]; S=pb.Su+pb.field(*[np.zeros((T,4,4)),np.zeros((T,4)),np.zeros((T,4,4)),np.zeros((T,4))])[2]
def sc_(s):
    z=0
    for j in range(q['L']):
        if pat[j]<0: continue
        I=np.where(pb.pats[pat[j]])[0]; r_=yt[j,I]-pt.T[s+j,I]; A=S[s+j][np.ix_(I,I)]; z-=.5*np.linalg.slogdet(A)[1]+(hy['nu']+len(I))/2*np.log1p(r_@np.linalg.solve(A,r_)/hy['nu'])
    for c in np.where(np.isfinite(y0))[0]: z-=.5*np.log(lv[s+l0,c])+2.5*np.log1p((y0[c]-p[s+l0,c])**2/lv[s+l0,c]/4)
    return z
print('score err',max(abs(sc_(s)-o[s]) for s in (0,17,200)))
t=time.time(); r_=solve(pb); print('solve',time.time()-t,metrics(segs,r_['starts'],24))
