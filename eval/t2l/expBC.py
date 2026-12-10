import numpy as np, json
from t2l import Rail, ride, towed_linear
rng=np.random.default_rng(0)
def sine(f=2,A=0.4,n=25): tp=np.linspace(0,1,n); return Rail(tp,0.5+A*np.sin(2*np.pi*f*tp))
def logi(n=15): tp=np.linspace(0,1,n); return Rail(tp,0.1+0.8/(1+np.exp(-14*(tp-0.5))))
res={}
# C: zero-g towed load, flip symmetry + "is it an EMA of curvature?"
for name,rail in [("sine",sine()),("logistic",logi())]:
    for mode,kw in [("zero-g towed",dict(g=0.0,L=0.15)),("gravity pendulum",dict(g=20.0,L=0.15))]:
        a=ride(rail,**kw); b=ride(rail,flip=True,**kw)
        asym=np.max(np.abs(np.abs(a["rel"])-np.abs(b["rel"])))/np.max(np.abs(a["rel"]))
        r=dict(flip_asym=float(asym))
        if kw["g"]==0:
            ema=towed_linear(a["k"][None],2e-4,kw["L"])[0]
            r["corr_with_EMA_of_curvature"]=float(np.corrcoef(a["rel"],ema)[0,1])
        res[f"{name} / {mode}"]=r
# B: rope slack vs crest curvature, sweep g
rail=sine(); kmax=float(np.max(-rail.k))  # crest curvature (negative k = hill)
print("crest curvature",kmax)
for g in [5,10,20,40,60,80,120,200]:
    for flip in (False,True):
        a=ride(rail,g=g,L=0.15,rope=True,flip=flip)
        imp=a["J"][a["J"]>0]
        res[f"rope g={g} flip={flip}"]=dict(g_over_crest_k=g/kmax,impacts=int(imp.size),max_impulse=float(imp.max() if imp.size else 0),slack_frac=float(a["slack"].mean()))
        # where are the impacts relative to crests
        if imp.size and not flip:
            si=a["s"][a["J"]>0]; ks=np.interp(si,a["s"],a["k"])
            res[f"rope g={g} flip={flip}"]["k_at_impacts"]=[round(float(x),1) for x in ks[:6]]
for k,v in res.items(): print(k,v)
json.dump(res,open("expBC.json","w"),indent=1)
