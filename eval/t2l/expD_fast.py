import numpy as np, json
from scipy.integrate import solve_ivp
from scipy.interpolate import make_interp_spline
from scipy.signal import cont2discrete, lfilter
from scipy.spatial import cKDTree
def hros(t,u): x,y,z,w=u; return [-y-z, x+0.25*y+w, 3+x*z, -0.5*z+0.05*w]
def lor(t,u): x,y,z=u; return [10*(y-x), x*(28-z)-y, x*y-8/3*z]
SYS={"hyperchaotic Rossler (4D)":(hros,[-10,-6,0,10],6.0),"Lorenz (3D control)":(lor,[1,1,20],0.75)}
def run(name,ppl,Tloops=600):
    f,u0,per=SYS[name]
    T=per*Tloops; dtp=per/ppl
    sol=solve_ivp(f,(0,T+50*per),u0,rtol=1e-10,atol=1e-10,dense_output=True)
    tp=np.arange(50*per,T+50*per,dtp); xp=sol.sol(tp)[0]
    sp=make_interp_spline(tp,xp,k=3)
    h=dtp/8; tg=np.arange(tp[0],tp[-1],h); X=sp(tg); D1=sp(tg,1); D2=sp(tg,2); D3=sp(tg,3)
    om=8*np.pi/per; z=0.7
    loads=[]
    for w in (om,2*om):   # two cables, driven by x itself (no derivatives)
        b,a,_=cont2discrete(([[1.0]],[1,2*z*w,w*w]),h,method="bilinear"); p=lfilter(b.ravel(),a,X)
        b2,a2,_=cont2discrete(([[1.0,0]],[1,2*z*w,w*w]),h,method="bilinear"); q=lfilter(b2.ravel(),a2,X)
        loads+= [p*w*w, q*w]
    tau=int(round(per/8/h)); lag=lambda k: np.roll(X,k*tau)
    burn=int(10*per/h); hz=int(per/4/h)
    idx=np.arange(burn,len(tg)-hz,4); y=X[idx+hz]
    full=sol.sol(tg[idx])
    feats={"ride (x,x',x'')":[X,D1,D2],"ride + x''' (3rd deriv)":[X,D1,D2,D3],
           "ride + 1 load state":[X,D1,D2,loads[0]],"ride + 1 delay":[X,D1,D2,lag(1)],
           "ride + 2 load states":[X,D1,D2,loads[0],loads[1]],"ride + 2 delays":[X,D1,D2,lag(1),lag(2)],
           "ride + 4 load states (2 cables)":[X,D1,D2]+loads}
    out={}
    ntr=int(0.7*len(idx))
    def knn(F):
        F=(F-F[:ntr].mean(0))/F[:ntr].std(0); tr=cKDTree(F[:ntr]); d,j=tr.query(F[ntr:],k=5); pred=y[:ntr][j].mean(1)
        return float(np.sqrt(np.mean((pred-y[ntr:])**2))/np.std(y[ntr:]))
    for k,v in feats.items(): out[k]=round(knn(np.stack([a[idx] for a in v],1)),4)
    out["true full state (oracle)"]=round(knn(full.T),4)
    return out
res={}
for name in SYS:
    for ppl in (20,40):
        r=run(name,ppl); res[f"{name}, {ppl} pins/loop"]=r; print(name,ppl,r,flush=True)
json.dump(res,open("expD_fast.json","w"),indent=1)
