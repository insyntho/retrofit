import numpy as np, json
from t2l import Rail, ride
def sine(f=2,A=0.4,n=25): tp=np.linspace(0,1,n); return Rail(tp,0.5+A*np.sin(2*np.pi*f*tp))
def damped(n=30): tp=np.linspace(0,1,n); return Rail(tp,0.5+0.4*np.exp(-2.5*tp)*np.cos(2*np.pi*3*tp))
def expd(n=15): tp=np.linspace(0,1,n); return Rail(tp,0.1+0.8*np.exp(-5*tp))
res={}
def fir_r2(a, win=1.0, step=50, lam=1e-6, quad=False):
    # predict load angle from causal curvature history (linear / +quadratic) -> how much of it is "curvature in a costume"
    k=a["k"][::step]; y=a["rel"][::step]; m=int(win/(2e-4*step))
    rows=[k[i-m:i+1][::-1] for i in range(m,len(k))]; Xf=np.array(rows); yy=y[m:]
    if quad: Xf=np.hstack([Xf,Xf[:,::4]**2, np.abs(Xf[:,::4])])
    Xf=np.hstack([Xf,np.ones((len(Xf),1))])
    w=np.linalg.solve(Xf.T@Xf+lam*np.eye(Xf.shape[1]),Xf.T@yy); return float(1-np.var(yy-Xf@w)/np.var(yy))
for name,rail in [("sine",sine()),("damped wave",damped()),("exp decay",expd())]:
    a=ride(rail,g=0.0,L=0.15); b=ride(rail,g=20.0,L=0.15)
    res[name]=dict(towed_R2_linear_in_curv_history=fir_r2(a),towed_R2_lin_plus_quad=fir_r2(a,quad=True),
                   pend_R2_linear=fir_r2(b),pend_R2_lin_plus_quad=fir_r2(b,quad=True))
    kmin=-rail.k.min(); kmaxv=rail.k.max()
    for g in [0.5*kmin,0.9*kmin,1.1*kmin,2*kmin]:
        for flip in (False,True):
            r=ride(rail,g=g,L=0.15,rope=True,flip=flip)
            on=np.flatnonzero(np.diff(r["slack"].astype(int))==1)+1
            res[f"{name} rope g/hill_k={g/kmin:.1f} flip={flip}"]=dict(impacts=int((r["J"]>0).sum()),max_J=round(float(r["J"].max()),3),
                slack_onset_k=[round(float(r["k"][i]),1) for i in on[:5]], hill_k=round(float(kmin),1),valley_k=round(float(kmaxv),1))
for k,v in res.items(): print(k,v)
json.dump(res,open("expBC2.json","w"),indent=1)
