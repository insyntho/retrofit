import modal, io
app=modal.App("retrofit-t2l-bench")
img=modal.Image.debian_slim().pip_install("torch","numpy")
vol=modal.Volume.from_name("retrofit-t2l",create_if_missing=True)
CFGS=[([0],"moment only"),([0,1,2],"moment + short/long cabin (current)"),([0,3,4,5,6,7],"moment + arc-length rack (5 cables)"),
      ([8],"clock accel y''(t) only"),([8,9,10,11,12,13],"clock accel + clock rack"),([0,8],"moment + clock accel"),
      ([0,8,9,10,11,12,13],"moment + clock accel + clock rack"),(list(range(14)),"everything")]
@app.function(image=img,gpu="L4",timeout=3600,volumes={"/d":vol},max_containers=8)
def train(ci):
    import numpy as np, torch, torch.nn as nn
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    cols,name=CFGS[ci]
    z=np.load("/d/mix.npz"); X=torch.tensor(z["X"]).float(); L=torch.tensor(z["L"]).long(); J=torch.tensor(z["J"]).float()
    dev="cuda"; n=len(L); ntr=int(.8*n)
    ce=nn.CrossEntropyLoss(ignore_index=-1); bce=nn.BCEWithLogitsLoss()
    class Global(nn.Module):
        def __init__(s,c):
            super().__init__()
            s.f=nn.Sequential(nn.Conv1d(c,64,7,padding=3),nn.GELU(),nn.Conv1d(64,96,7,padding=3),nn.GELU(),nn.Conv1d(96,128,7,padding=3),nn.GELU(),
                              nn.Conv1d(128,128,5,padding=4,dilation=2),nn.GELU(),nn.Conv1d(128,128,5,padding=8,dilation=4),nn.GELU())
            s.j=nn.Conv1d(128,1,1); s.h=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,16))
        def forward(s,x):
            f=s.f(x); g=torch.cat([f.mean(2),f.amax(2)],1); return s.h(g), s.j(f)[:,0]
    heads=[(0,3,0),(3,5,1),(5,7,2),(7,9,3),(9,12,4),(12,16,5)]
    def auc(p,y):
        o=np.argsort(p); r=np.empty(len(p)); r[o]=np.arange(len(p)); n1=y.sum(); n0=len(y)-n1; return (r[y==1].sum()-n1*(n1-1)/2)/(n1*n0)
    rs=[]
    for seed in range(3):
        torch.manual_seed(seed); perm=torch.randperm(n,generator=torch.Generator().manual_seed(seed)); tr,va=perm[:ntr],perm[ntr:]
        Xc=X[:,cols]; mu=Xc[tr].mean((0,2),keepdim=True); sd=Xc[tr].std((0,2),keepdim=True)+1e-6; Xc=((Xc-mu)/sd).to(dev); Ld,Jd=L.to(dev),J.to(dev)
        m=Global(len(cols)).to(dev); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-4)
        E=30; sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=E*((ntr+255)//256))
        for ep in range(E):
            m.train(); p=tr[torch.randperm(ntr)]
            for i in range(0,ntr,256):
                b=p[i:i+256].to(dev); o,j=m(Xc[b]); loss=bce(j,Jd[b])*3+sum(ce(o[:,a:c],Ld[b,k]) for a,c,k in heads)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        m.eval(); vd=va.to(dev)
        with torch.no_grad(): o,j=m(Xc[vd])
        Lv=Ld[vd]; seq=(Lv[:,4]==1).cpu().numpy(); r={}
        r["join AUC"]=auc(torch.sigmoid(j).cpu().numpy()[seq].ravel(),J[va].numpy()[seq].ravel())
        pure=Lv[:,4]==0
        r["rune ALL4 (pure)"]=torch.stack([(o[pure,a:c].argmax(1)==Lv[pure,k]).float() for a,c,k in heads[:4]]).prod(0).mean().item()
        r["osc acc (pure)"]=(o[pure,7:9].argmax(1)==Lv[pure,3]).float().mean().item()
        r["kind acc"]=(o[:,9:12].argmax(1)==Lv[:,4]).float().mean().item()
        sm=Lv[:,4]==2; r["sum recall"]=(o[sm,9:12].argmax(1)==2).float().mean().item()
        sq=Lv[:,4]==1; r["#pieces acc (seq)"]=(o[sq,12:16].argmax(1)==Lv[sq,5]).float().mean().item()
        rs.append(r); print(name,seed,r,flush=True)
    return name,{k:(float(np.mean([r[k] for r in rs])),float(np.std([r[k] for r in rs]))) for k in rs[0]}
@app.local_entrypoint()
def main():
    import json
    with vol.batch_upload(force=True) as b: b.put_file("/tmp/mix.npz","/mix.npz")
    res=list(train.map(range(len(CFGS))))
    for name,agg in res: print(f"{name:42s} "+"  ".join(f"{k} {m:.3f}±{s:.3f}" for k,(m,s) in agg.items()))
    json.dump(res,open("/home/user/exp/bench.json","w"),indent=1)
