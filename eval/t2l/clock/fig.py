import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, json
from detector import Rail, rack, peaks, split, tone_fn, U_STAR
from run_rails import R
rep=json.load(open("rails.json")); tp=np.linspace(0,1,121); Q=np.linspace(0,1,2001)
names=list(R); fig,ax=plt.subplots(2,len(names),figsize=(4*len(names),7))
for j,n in enumerate(names):
    rail=Rail(tp,R[n](tp)); f,E,_=rack(rail); r=rep[n]
    a=ax[0,j]; a.plot(Q,rail(Q),'k',lw=2,label='rail')
    if r.get('tones'):
        tt=split(rail,[x['cycles'] for x in r['tones']]); comps=[tone_fn(*x) for x in tt]
        for c,x in zip(comps,tt): a.plot(Q,c(Q)+0.5,lw=1,label=f"tone {x[0]:.2f} cyc (+0.5)")
        a.plot(Q,rail(Q)-sum(c(Q) for c in comps),'C3--',lw=1.2,label='trend = rail - tones')
    a.set_title(f"{n}\nliteral: {r['literal_compressed'][:22]}\nsplit: {r['sum_split']}",fontsize=8); a.legend(fontsize=6)
    b=ax[1,j]; b.semilogx(f/np.sqrt(U_STAR),E/E.max(),'C2'); b.set_xlabel("tone cycles per box (cable freq / sqrt(u*))",fontsize=7)
    for p in r['rack_peaks_cycles']: b.axvline(p,color='C2',ls=':')
    b.set_title("clock rack energy (tension-only cables, taut-guaranteed)",fontsize=7)
plt.tight_layout(); plt.savefig("/mnt/project-files/gallery/t2l/clock_rack_sum_detector.png",dpi=100)
