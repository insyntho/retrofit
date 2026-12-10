# rack driven by the clock trolley's vertical acceleration y''(t) (linear in y) instead of arc-length curvature
import numpy as np, json
from scipy.interpolate import make_interp_spline
from scipy.signal import find_peaks
from t2l import linear_cabin
H=1e-3; OM=np.exp(np.linspace(np.log(2),np.log(400),80)); rng=np.random.default_rng(2)
def ypp(g,c):
    n=max(10,int(10*c)+1); tp=np.linspace(0,1,n); sp=make_interp_spline(tp,g(tp),k=3); t=np.arange(0,1,H); return sp(t,1)  # drive = y' so cabin(-d/dt) sees y''
def top2(d,z):
    E=np.log(np.array([linear_cabin(d[None],H,w,z)[2][0].mean() for w in OM])); pk,_=find_peaks(E,prominence=0.3); top=pk[np.argsort(E[pk])[::-1][:2]]; return OM[top]/(2*np.pi)
res={}
for ratio in [None,1.5,2,3,4]:
    hits={"clock rack Q=3.2":0,"clock rack Q=10":0}; n=20
    for _ in range(n):
        c1=rng.uniform(1.5,3); p1,p2=rng.uniform(0,2*np.pi,2)
        if ratio is None: g=lambda t: 0.5+0.3*np.sin(2*np.pi*c1*t+p1); cs=None; cmax=c1
        else:
            c2=c1*ratio; a2=0.35/ratio**1.5; cmax=c2; cs=(c1,c2)
            g=lambda t: 0.5+0.3*np.sin(2*np.pi*c1*t+p1)+a2*np.sin(2*np.pi*c2*t+p2)
        d=ypp(g,cmax)
        for z,name in [(0.157,"clock rack Q=3.2"),(0.05,"clock rack Q=10")]:
            fs=top2(d,z)
            hits[name]+= (len(fs)==2) if cs is None else (len(fs)==2 and all(np.min(np.abs(fs/cc-1))<0.25 for cc in cs))
    res["pure tone: false 2nd tone" if ratio is None else f"two tones ratio {ratio}: both found"]={k:v/n for k,v in hits.items()}
for k,v in res.items(): print(k,v)
json.dump(res,open("expA3.json","w"),indent=1)
