#!/usr/bin/env python
"""Offline comparison of loop-count policies from the records of ouro_depth.py (CPU).

Prints suffix loss by number of loops, per-text and per-token choices in hindsight, probability
mixtures over loops, a learned soft gate and early-exit rules. Exits here only change the readout;
ouro_exit.py measures what happens when the later loops are really skipped or deferred.
Usage: python experiments/ouro_depth_report.py <work directory>
"""

import sys

import torch
W=sys.argv[1]+"/"; torch.set_num_threads(8)
D=("wiki","code","math-web","papers"); R={d:torch.load(W+f"depth-{d}.pt") for d in D}
S=slice(511,1023); P=slice(0,511)
print("loss by loops"); 
for d in D: print(d,[round(x,4) for x in R[d]["loss"][64:,S].mean((0,1)).tolist()],"acc",[round(x,3) for x in R[d]["right"][64:,S].mean((0,1)).tolist()])
print("variants (a=-.5,-.25,.25,.5,1 | T=.8,.9,1.1,1.25) gain over loop4")
for d in D: print(d,[round(x,4) for x in (R[d]["loss"][64:,S,3].mean()-R[d]["variant"][64:,S].mean((0,1))).tolist()])
for d in D:
    L=R[d]["loss"][64:]; doc=L[:,S].mean(1); pre=L[:,P].mean(1)
    for n in (4,8):
        b=doc[:,:n].argmin(1); c=pre[:,:n].argmin(1)
        print(d,n,"best loops per doc",torch.bincount(b,minlength=n).tolist(),"oracle gain",round((doc[:,3]-doc[:,:n].amin(1)).mean().item(),5),"prefix-chosen gain",round((doc[:,3]-doc.gather(1,c[:,None])[:,0]).mean().item(),5))
    t=L[:,S,:4]; print(d,"token oracle 1-4",round(t.amin(-1).mean().item(),4),"share best at",[round(x,3) for x in torch.bincount(t.argmin(-1).flatten(),minlength=4).div(t[...,0].numel()).tolist()])
    g=R[d]["gate"][64:,S,:4]; rem=torch.ones_like(g[...,0]); w=[]
    for k in range(3): w.append(g[...,k]*rem); rem=rem*(1-g[...,k])
    w=torch.stack(w+[rem],-1); print(d,"native gate mean weights",[round(x,3) for x in w.mean((0,1)).tolist()],"prob mix by native gate gain",round((t[...,3].mean()+ (w*(-t).exp()).sum(-1).log().mean()).item(),4))
def em(p,it=300,prior=None):
    w=torch.full(p.shape[:-2]+(p.shape[-1],),1/p.shape[-1],dtype=p.dtype)
    for _ in range(it):
        r=p*w[...,None,:]; r=r/r.sum(-1,keepdim=True); s=r.sum(-2)
        if prior is not None: s=s+prior
        w=s/s.sum(-1,keepdim=True)
    return w
for n in (4,8):
    fit=torch.cat([(-R[d]["loss"][:64,:,:n]).double().exp().flatten(0,1) for d in D]); w=em(fit)
    print("global prob mix",n,[round(x,3) for x in w.tolist()])
    for d in D:
        p=(-R[d]["loss"][64:,:,:n]).double().exp(); base=R[d]["loss"][64:,S,3].mean().item()
        a=-(p[:,S]@w).log().mean().item(); wd=em(p[:,P],100,50*w); b=-(p[:,S]*wd[:,None]).sum(-1).log().mean().item()
        wo=em((-R[d]["loss"][:64,:,:n]).double().exp().flatten(0,1)); c=-(p[:,S]@wo).log().mean().item()
        roll=-(p[:,S]*wd.roll(1,0)[:,None]).sum(-1).log().mean().item()
        print("  ",d,"gain global",round(base-a,4),"domain weights",round(base-c,4),"doc weights",round(base-b,4),"other doc's weights",round(base-roll,4))

import torch, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as GB
W=sys.argv[1]+"/"; torch.set_num_threads(8)
D=("wiki","code","math-web","papers"); R={d:torch.load(W+f"depth-{d}.pt") for d in D}; S=slice(511,1023)
def cat(key,fit): return torch.cat([R[d][key][:64].flatten(0,1) if fit else R[d][key][64:,S].flatten(0,1) for d in D])
def feats(fit,k):  # signals available after loop k (1-based)
    x=[cat("top",fit)[:,:k].clamp(1e-6,1-1e-6).logit(),cat("entropy",fit)[:,:k],cat("gate",fit)[:,:k]]
    if k>1: x+= [cat("kl",fit)[:,1:k].clamp_min(1e-8).log(),cat("change",fit)[:,1:k]]
    return torch.cat(x,1)
# 1. soft gate over the four readouts (probability mixture)
import torch.nn as nn
x,y=feats(True,4),feats(False,4); m,s=x.mean(0),x.std(0); x,y=(x-m)/s,(y-m)/s
lp,lq=-cat("loss",True)[:,:4],-cat("loss",False)[:,:4]; torch.manual_seed(0)
for name,inp in (("constant",False),("gate",True)):
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,4)); opt=torch.optim.AdamW(net.parameters(),1e-3)
    for e in range(8):
        for i in torch.randperm(len(x)).split(4096):
            f=x[i] if inp else x[i]*0; loss=-(net(f).log_softmax(-1)+lp[i]).logsumexp(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): g=((net(y if inp else y*0).log_softmax(-1)+lq).logsumexp(-1)-lq[:,3]).view(4,128,-1).mean(2)
    print("soft",name,"gain per domain",[round(v,4) for v in g.mean(1).tolist()],"mean",round(g.mean().item(),4),"se",round((g.std(1).pow(2)/128).sum().sqrt().item()/4,5))
# 2. hard exit
L,Q=cat("loss",True)[:,:4],cat("loss",False)[:,:4]; A=cat("right",False)[:,:4]
print("fixed loss",[round(v,4) for v in Q.mean(0).tolist()],"acc",[round(v,4) for v in A.mean(0).tolist()])
FX,FY=[feats(True,k).numpy() for k in (1,2,3)],[feats(False,k).numpy() for k in (1,2,3)]
sub=np.random.default_rng(0).permutation(len(L))[:120000]
def at(stop): return round((stop.float()+1).mean().item(),3),round(Q.gather(1,stop[:,None]).mean().item(),4),round(A.gather(1,stop[:,None]).mean().item(),4)
def line(c): a=Q.mean(0).tolist(); k=min(int(c)-1,2); return a[k]+(c-1-k)*(a[k+1]-a[k])
for lam in (0.003,0.01,0.02,0.04,0.08,0.15):
    v=L[:,3].clone(); stopq=torch.full((len(Q),),3)
    for k in (2,1,0):
        gain=(L[:,k]-v-lam).numpy(); h=GB(max_iter=120,learning_rate=.08,max_leaf_nodes=15,min_samples_leaf=200,random_state=0).fit(FX[k][sub],gain[sub])
        stop=torch.tensor(h.predict(FX[k]))<0; v=torch.where(stop,L[:,k],v+lam)
        stopq=torch.where(torch.tensor(h.predict(FY[k]))<0,torch.tensor(k),stopq)
    c,l,a=at(stopq); print("learned",lam,c,l,a,"| fixed line at same cost",round(line(c),4))
def rule(sig,t,above):
    stop=torch.full((len(Q),),3)
    for k in (2,1,0): stop=torch.where((sig[:,k]>t) if above else (sig[:,k]<t),torch.tensor(k),stop)
    return at(stop)
top=cat("top",False); ent=cat("entropy",False); g=cat("gate",False); kl=cat("kl",False).clone(); kl[:,0]=9e9
cum=1-torch.cumprod(1-g[:,:4],1)
for n,sig,ts,ab in (("top prob",top,(.5,.7,.8,.9,.95,.98,.99,.999),True),("KL",kl,(.3,.1,.05,.02,.01,.003,.001),False),("native exit cdf",cum,(.3,.5,.6,.7,.8,.9,.95),True)):
    for t in ts: r=rule(sig,t,ab); print(n,t,*r,"| line",round(line(r[0]),4))
