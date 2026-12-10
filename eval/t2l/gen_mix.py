import sys, numpy as np, multiprocessing as mp
sys.path.insert(0,"/home/user/retrofit")
from eval.human_battery import make_one, rune_spec, OBJECTS, T_DENSE, mixed_spec
from scipy.interpolate import make_interp_spline
from t2l import linear_cabin, AX
N=128; TG=np.linspace(0,1,N); Z=0.157
def lognorm(h): h=np.sqrt(np.maximum(h,0)); return np.log(h/(h.max()+1e-12)+1e-3)
def follow(E,ds,rate):
    from scipy.signal import lfilter
    a=np.exp(-rate*ds); return lfilter([1-a],[1,-a],E)
def feats(tp,yp):
    sp=make_interp_spline(tp,yp,k=3)
    t=np.linspace(0,1,8001); y1,y2=sp(t,1),sp(t,2); spd=np.hypot(AX,y1)
    s=np.concatenate([[0],np.cumsum(.5*(spd[1:]+spd[:-1])*np.diff(t))]); L=s[-1]
    k=AX*y2/spd**3
    su=np.linspace(0,L,4001); ds=su[1]; ku=np.interp(su,s,k); tu=np.interp(su,s,t)
    om_s=2*np.pi*max(np.abs(k).max(),1e-9); om_l=2*np.pi*max(np.trapezoid(np.abs(k),s)/L,1e-9)
    out=[np.interp(TG,t,np.arcsinh(k/4))]
    for om in (om_s,om_l):
        E=linear_cabin(ku[None],ds,om,Z)[2][0]; out.append(np.interp(TG,tu,lognorm(follow(E,ds,2*Z*om))))
    for om in np.exp(np.linspace(np.log(om_l),np.log(4*om_s),5)):   # arc-length rack, 5 cables
        E=linear_cabin(ku[None],ds,om,Z)[2][0]; out.append(np.interp(TG,tu,lognorm(follow(E,ds,2*Z*om))))
    tt=np.linspace(0,1,4001); dt=tt[1]; d1=sp(tt,1); a=sp(tt,2)
    out.append(np.interp(TG,tt,np.arcsinh(a/(np.std(a)+1e-9))))   # clock trolley vertical accel y''(t)
    for f in (1,2,4,8,16):                                          # clock rack (seismometers), fixed cycles per box
        om=2*np.pi*f; E=linear_cabin(d1[None],dt,om,Z)[2][0]; out.append(np.interp(TG,tt,lognorm(follow(E,dt,2*Z*om))))
    return np.stack(out).astype(np.float32)
def chunk(a):
    n,seed=a; rng=np.random.default_rng(seed); X=[];L=[];J=[]
    while len(L)<n:
        mixed=rng.random()<0.5
        try:
            if mixed:
                spec,tp,_,_,_=make_one(rng,lambda k:mixed_spec(rng,k),(12,25))
                P=spec.params
                if P["kind"]=="sequence": kind=1; npc=len(P["pieces"]); cuts=spec.extra["cuts"]
                else: kind=2; npc=2; cuts=[]
                lab=(-1,-1,-1,-1,kind,npc-1)
            else:
                y,x,m,osc=OBJECTS[int(rng.integers(len(OBJECTS)))]
                spec,tp,_,_,_=make_one(rng,lambda k:rune_spec(rng,y,x,m,osc,k),(8,25))
                cuts=[]; lab=(("plain","log","logit").index(y),("plain","log").index(x),m-1,int(osc),0,0)
            yd=spec.fn(T_DENSE); yp=0.06+0.94*(spec.fn(tp)-yd.min())/np.ptp(yd)
            f=feats(np.asarray(tp,float),yp)
        except Exception: continue
        if not np.all(np.isfinite(f)): continue
        j=np.zeros(N,np.float32)
        for c in cuts: j[np.abs(TG-c)<=0.03]=1
        X.append(f);L.append(lab);J.append(j)
    return np.array(X),np.array(L),np.array(J)
if __name__=="__main__":
    n=int(sys.argv[1]); W=4
    with mp.get_context("fork").Pool(W) as p: parts=p.map(chunk,[(n//(8*W),7000+i) for i in range(8*W)])
    X,L,J=(np.concatenate([p[i] for p in parts]) for i in range(3))
    np.savez(sys.argv[2],X=X,L=L,J=J); print(X.shape,"kinds",np.bincount(L[:,4]),"pieces",np.bincount(L[:,5]))
