import numpy as np, json
from t2l import Rail, linear_cabin
from scipy.signal import find_peaks
H=1e-3
def rail_k(f, n=None):
    n=n or max(10,int(10*f_cycles(f))+1); tp=np.linspace(0,1,n); r=Rail(tp,f(tp)); s=np.arange(0,r.L,H); return s,np.interp(s,r.s,r.k),r.L
f_cycles=lambda f: getattr(f,"c",3)
OM=np.exp(np.linspace(np.log(2),np.log(400),80))
def rack_spec(k,zeta):
    return np.array([linear_cabin(k[None],H,w,zeta)[2][0].mean()/w**0 for w in OM])
def rack_period(k,zeta,OMs=OM):
    E=np.array([linear_cabin(k[None],H,w,zeta)[2][0].mean() for w in OMs]); i=int(np.argmax(E))
    if 0<i<len(OMs)-1:
        y0,y1,y2=np.log(E[i-1:i+2]); d=0.5*(y0-y2)/(y0-2*y1+y2); lw=np.log(OMs[i])+d*(np.log(OMs[1])-np.log(OMs[0]))
    else: lw=np.log(OMs[i])
    return 2*np.pi/np.exp(lw)
def zc_period(s,k):
    z=np.flatnonzero(np.sign(k[1:])!=np.sign(k[:-1]))
    if len(z)<2: return np.nan
    return 2*np.mean(np.diff(s[z]))
if __name__=="__main__":
    res={"single tone: rel. period error (median over 20 phases/amps)":{}}
    rng=np.random.default_rng(1)
    for c in [1,1.5,2,3,6]:
        errs={"rack Q=3.2 (repo zeta)":[], "rack Q=10":[], "rack 5 cables Q=3.2":[], "moment zero-crossings":[]}
        for _ in range(20):
            ph=rng.uniform(0,2*np.pi); A=rng.uniform(0.15,0.4)
            g=lambda t: 0.5+A*np.sin(2*np.pi*c*t+ph); g.c=c
            s,k,L=rail_k(g); P=L/c   # truth in arc length is not uniform; use mean arc length per cycle
            errs["rack Q=3.2 (repo zeta)"].append(abs(rack_period(k,0.157)/P-1))
            errs["rack Q=10"].append(abs(rack_period(k,0.05)/P-1))
            errs["rack 5 cables Q=3.2"].append(abs(rack_period(k,0.157,np.exp(np.linspace(np.log(4),np.log(200),5)))/P-1))
            errs["moment zero-crossings"].append(abs(zc_period(s,k)/P-1))
        res["single tone: rel. period error (median over 20 phases/amps)"][f"{c} cycles"]={k_:round(float(np.nanmedian(v)),3) for k_,v in errs.items()}
    # two tones: does the rack show 2 resonances? vs FFT of the moment
    res["two tones: fraction resolved into 2 peaks (20 draws)"]={}
    for ratio in [1.5,2,3,4]:
        hits={"rack Q=3.2":0,"rack Q=10":0,"FFT of moment (Hann)":0}
        for _ in range(20):
            c1=rng.uniform(1.5,3); c2=c1*ratio; a2=0.35/ratio**1.5; p1,p2=rng.uniform(0,2*np.pi,2)
            g=lambda t: 0.5+0.3*np.sin(2*np.pi*c1*t+p1)+a2*np.sin(2*np.pi*c2*t+p2); g.c=c2
            s,k,L=rail_k(g)
            for z,name in [(0.157,"rack Q=3.2"),(0.05,"rack Q=10")]:
                E=np.log(rack_spec(k,z)); pk,_=find_peaks(E,prominence=0.3); hits[name]+=len(pk)>=2
            F=np.abs(np.fft.rfft((k-k.mean())*np.hanning(k.size),n=8*k.size)); fr=np.fft.rfftfreq(8*k.size,H)
            sel=fr<60; pk,_=find_peaks(np.log(F[sel]+1e-9),prominence=0.3*1); 
            top=pk[np.argsort(F[sel][pk])[::-1][:2]] if len(pk) else []
            ok=len(top)==2 and all(min(abs(fr[top]*L-cc))<0.35*cc for cc in (c1,c2))
            hits["FFT of moment (Hann)"]+=ok
        res["two tones: fraction resolved into 2 peaks (20 draws)"][f"ratio {ratio}"]={k_:v/20 for k_,v in hits.items()}
    for k_,v in res.items():
        print(k_); [print("  ",a,b) for a,b in v.items()]
    json.dump(res,open("expA.json","w"),indent=1)
