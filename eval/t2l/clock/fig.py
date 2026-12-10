import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, json
from detector import Rail, rack, peaks, split, tone_fn, U_STAR
from run_rails import R
rep=json.load(open("rails.json")); tp=np.linspace(0,1,401); Q=np.linspace(0,1,2001)
names=list(R); fig,ax=plt.subplots(3,len(names),figsize=(4*len(names),10))
for j,n in enumerate(names):
    rail=Rail(tp,R[n](tp)); f,E,_=rack(rail); r=rep[n]
    a=ax[0,j]; a.plot(Q,rail(Q),'k',lw=2,label='rail')
    if r.get('tones'):
        tt=split(rail,[x['cycles'] for x in r['tones']]); comps=[tone_fn(*x) for x in tt]
        trend=rail(Q)-sum(c(Q) for c in comps)
        a.plot(Q,trend+sum(c(Q) for c in comps),'y:',lw=3,label='trend + tones (should sit on the rail)')
        a2=ax[1,j]
        for c,x in zip(comps,tt): a2.plot(Q,c(Q),lw=1.2,label=f"tone {x[0]:.2f} cycles")
        a2.plot(Q,trend-trend.mean(),'C3--',lw=1.2,label='trend (mean removed)'); a2.legend(fontsize=6); a2.set_title("the pieces the detector found",fontsize=8)
    a.set_title(f"{n}  {'SPLIT OK' if r.get('tones') and len(r['tones'])>1 or (r.get('trend_word') not in (None,'ε')) else ''}\nliteral: {r['literal_compressed'][:22]}\nsplit: {r['sum_split']}",fontsize=8); a.legend(fontsize=6)
    b=ax[2,j]; b.semilogx(f/np.sqrt(U_STAR),E/E.max(),'C2'); b.set_xlabel("tone cycles per box (cable freq / sqrt(u*))",fontsize=7)
    for p in r['rack_peaks_cycles']: b.axvline(p,color='C2',ls=':')
    b.set_title("clock rack <z^2> (hinged arms, start-up removed)",fontsize=7)
plt.tight_layout(); plt.savefig("/mnt/project-files/gallery/t2l/clock_rack_sum_detector.png",dpi=100)
