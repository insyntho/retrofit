import numpy as np, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from t2l import Rail, ride, linear_cabin
from scipy.interpolate import make_interp_spline
fig,ax=plt.subplots(2,3,figsize=(17,9.5)); ax=ax.ravel()
tp=np.linspace(0,1,30); yp=0.5+0.4*np.exp(-2.5*tp)*np.cos(2*np.pi*3*tp); rail=Rail(tp,yp)
# 1 rope: tension + impacts, normal vs flipped
g=0.5*(-rail.k.min())
for flip,c in [(False,"C0"),(True,"C3")]:
    r=ride(rail,g=g,L=0.15,rope=True,flip=flip)
    ax[0].plot(r["s"],np.where(r["slack"],np.nan,r["T"]),c,lw=1,label=f"cable tension ({'flipped rail' if flip else 'rail'})")
    for s in r["s"][r["J"]>0.05]: ax[0].axvline(s,color=c,ls=":",lw=1.2)
ax[0].set_title("Steel rope (slack allowed), gravity on.\nDotted = snap-taut impacts. Rail vs flipped rail: different spikes",fontsize=10); ax[0].set_xlabel("arc length"); ax[0].legend(fontsize=8)
# 2 zero-g towed: flip symmetric
a=ride(rail,g=0,L=0.15); b=ride(rail,g=0,L=0.15,flip=True)
ax[1].plot(a["s"],a["rel"],"C0",label="towed load angle, rail"); ax[1].plot(b["s"],-b["rel"],"C3--",label="minus angle, flipped rail")
ax[1].set_title(f"Zero-g towed load in drag: flip-exact (max diff {np.max(np.abs(a['rel']+b['rel'])):.0e})\nbut 99.99% = quadratic function of the past curvature",fontsize=10); ax[1].legend(fontsize=8); ax[1].set_xlabel("arc length")
# 3 spectrometer on a two-tone rail
H=1e-3; c1,c2=2.0,6.0; f=lambda t:0.5+0.3*np.sin(2*np.pi*c1*t+.3)+0.35/27**.5*np.sin(2*np.pi*c2*t+1.1)
tq=np.linspace(0,1,61); R=Rail(tq,f(tq)); s=np.arange(0,R.L,H); k=np.interp(s,R.s,R.k)
OM=np.exp(np.linspace(np.log(2),np.log(400),80))
Ea=[linear_cabin(k[None],H,w,.157)[2][0].mean() for w in OM]
sp=make_interp_spline(tq,f(tq),k=3); tt=np.arange(0,1,H); d1=sp(tt,1)
Ec=[linear_cabin(d1[None],H,w,.157)[2][0].mean() for w in OM]
ax[2].semilogx(OM/(2*np.pi)*1.0,np.array(Ec)/max(Ec),"C2",label="clock trolley rack (feels y''(t))  [x = cycles per box]")
ax[2].semilogx(OM/(2*np.pi)*R.L,np.array(Ea)/max(Ea),"C1",label="arc-length trolley rack (feels curvature)")
for c in (c1,c2): ax[2].axvline(c,color="k",ls=":",lw=1)
ax[2].set_title("Two tones (2 + 6 cycles): rack energy per cable.\nclock rack = 2 clean peaks; arc rack = smeared",fontsize=10); ax[2].legend(fontsize=8); ax[2].set_xlim(0.5,40)
# 4 takens
d=json.load(open("expD.json")); dfst=json.load(open("expD_fast.json"))
keys=["ride (x,x',x'')","ride + 2 load states","ride + 2 delays","ride + x''' (3rd deriv)","true full state (oracle)"]
for j,(nm,res) in enumerate([("hyperchaotic Rossler (4D), 40 pins/loop",d),("Lorenz (3D control), 40 pins/loop",d)]):
    vals=[res[nm][k] for k in keys]; vf=dfst[nm]["ride + 2 load states"]
    A=ax[3+j]; A.barh(keys+["ride + 2 load states (fast, damped)"],vals+[vf],color=["C7","C0","C2","C1","k","C0"])
    A.set_title(f"{nm}\nkNN forecast error, quarter loop ahead (lower = better)",fontsize=10); A.tick_params(labelsize=8)
# 6 text
bench=None
try: bench=json.load(open("bench.json"))
except Exception: pass
ax[5].axis("off")
if bench:
    txt="Rune benchmark (3 seeds, 32k curves)\n\n"+"\n".join(f"{n[:30]:30s} ALL4 {a['rune ALL4 (pure)'][0]:.3f}  sum {a['sum recall'][0]:.3f}" for n,a in bench)
    ax[5].text(0,1,txt,va="top",family="monospace",fontsize=8)
plt.tight_layout(); plt.savefig("/mnt/project-files/gallery/t2l/t2l_tests.png",dpi=110)
