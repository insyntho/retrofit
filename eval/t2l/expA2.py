import numpy as np, json
from expA import rail_k, rack_spec, OM, H
from scipy.signal import find_peaks
rng=np.random.default_rng(2)
def top2_freqs_rack(k,z):
    E=np.log(rack_spec(k,z)); pk,_=find_peaks(E,prominence=0.3); top=pk[np.argsort(E[pk])[::-1][:2]]; return OM[top]/(2*np.pi)
def top2_freqs_fft(k):
    F=np.abs(np.fft.rfft((k-k.mean())*np.hanning(k.size),n=8*k.size)); fr=np.fft.rfftfreq(8*k.size,H); sel=fr<70
    pk,_=find_peaks(np.log(F[sel]+1e-9),prominence=0.3); top=pk[np.argsort(F[sel][pk])[::-1][:2]]; return fr[top]
def match(fs,cs,L): return len(fs)==2 and all(np.min(np.abs(fs*L/cc-1))<0.25 for cc in cs)
res={}
for ratio in [None,1.5,2,3,4]:
    hits={"rack Q=3.2":0,"rack Q=10":0,"FFT of moment":0}; n=20
    for _ in range(n):
        c1=rng.uniform(1.5,3); p1,p2=rng.uniform(0,2*np.pi,2)
        if ratio is None:
            g=lambda t: 0.5+0.3*np.sin(2*np.pi*c1*t+p1); g.c=c1; cs=None
        else:
            c2=c1*ratio; a2=0.35/ratio**1.5
            g=lambda t: 0.5+0.3*np.sin(2*np.pi*c1*t+p1)+a2*np.sin(2*np.pi*c2*t+p2); g.c=c2; cs=(c1,c2)
        s,k,L=rail_k(g)
        for name,fs in [("rack Q=3.2",top2_freqs_rack(k,0.157)),("rack Q=10",top2_freqs_rack(k,0.05)),("FFT of moment",top2_freqs_fft(k))]:
            if cs is None: hits[name]+= len(fs)==2   # false alarm: second "tone" on a pure tone
            else: hits[name]+=match(fs,cs,L)
    res["pure tone: false 2nd tone" if ratio is None else f"two tones ratio {ratio}: both found"]={k_:v/n for k_,v in hits.items()}
for k_,v in res.items(): print(k_,v)
json.dump(res,open("expA2.json","w"),indent=1)
