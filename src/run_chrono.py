"""C2: chronological (temporal) split vs random. Train on the first 60% of windows
(chronological, no shuffle), evaluate on the last 40% (normal+anom). Within eval,
val=first 30%, test=last 70% (also chronological). Reports PCA counts and a
LogBERT-style masked-template sequence model under this leakage-free temporal split.
Usage: python src/run_chrono.py --cache data/bgl/bgl_cache.npz --out results_chrono_s0 --seed 0"""
import os, json, time, random, argparse, pickle
import numpy as np, torch
from sklearn.metrics import average_precision_score, roc_auc_score
import model as M, baselines as B
MASK,CLS=1,2; T0=time.time()
ap=argparse.ArgumentParser()
ap.add_argument("--cache",required=True); ap.add_argument("--out",required=True)
ap.add_argument("--win",type=int,default=100); ap.add_argument("--max_len",type=int,default=100)
ap.add_argument("--d_model",type=int,default=128); ap.add_argument("--layers",type=int,default=2)
ap.add_argument("--heads",type=int,default=4); ap.add_argument("--epochs",type=int,default=8)
ap.add_argument("--batch",type=int,default=128); ap.add_argument("--mask_ratio",type=float,default=0.25)
ap.add_argument("--topg",type=int,default=8); ap.add_argument("--train_cap",type=int,default=5000)
ap.add_argument("--seed",type=int,default=0)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); rng=random.Random(a.seed)
W=pickle.load(open(os.path.join(os.path.dirname(a.cache),f"windows_w{a.win}.pkl"),"rb"))
wins,V,ve=W["wins"],W["V"],W["ve"]
Bd=int(0.6*len(wins))                               # chronological boundary
train=[w for w in wins[:Bd] if w[3]==0][:a.train_cap]
evalw=wins[Bd:]; en=[w for w in evalw if w[3]==0]; ea=[w for w in evalw if w[3]==1]
def pad(items):
    L=a.max_len+1;n=len(items);tok=np.zeros((n,L),np.int64);attn=np.zeros((n,L),np.bool_)
    for i,(ids,cn,tb,lb,raw) in enumerate(items):
        m=len(ids);tok[i,0]=CLS;tok[i,1:1+m]=ids;attn[i,1+m:]=True
    return tok,attn
net=M.LogEncoder(V,a.max_len,d_model=a.d_model,nhead=a.heads,nlayers=a.layers,use_time=False)
opt=torch.optim.Adam(net.parameters(),lr=1e-3)
fwd=lambda tok,attn: net(tok,torch.zeros_like(tok),attn)
net.train()
for ep in range(a.epochs):
    rng.shuffle(train); tot=0;nb=0
    for i in range(0,len(train),a.batch):
        b=train[i:i+a.batch]
        if len(b)<4: continue
        tok,attn=pad(b); mt=tok.copy(); lb=np.full_like(tok,-100)
        for r in range(len(b)):
            v=[j for j in range(1,tok.shape[1]) if not attn[r,j]]; k=max(1,int(a.mask_ratio*len(v))); rng.shuffle(v)
            for j in v[:k]: lb[r,j]=tok[r,j]; mt[r,j]=MASK
        h,_=fwd(torch.from_numpy(mt),torch.from_numpy(attn))
        loss=torch.nn.functional.cross_entropy(net.mtm_logits(h).view(-1,V),torch.from_numpy(lb).view(-1),ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss); nb+=1
    print(f"epoch {ep+1}/{a.epochs} loss={tot/max(nb,1):.4f} elapsed={time.time()-T0:.0f}s",flush=True)
@torch.no_grad()
def seqscore(items):
    net.eval(); out=np.zeros(len(items))
    for i in range(0,len(items),128):
        b=items[i:i+128]; tok,attn=pad(b); vc=np.zeros(len(b))
        for pas_ in range(2):
            mt=tok.copy(); lb=np.full_like(tok,-100)
            for r in range(len(b)):
                v=[j for j in range(1,tok.shape[1]) if not attn[r,j]]; rng.shuffle(v)
                for j in v[pas_::2]: lb[r,j]=tok[r,j]; mt[r,j]=MASK
            logits=net.mtm_logits(fwd(torch.from_numpy(mt),torch.from_numpy(attn))[0])
            for r in range(len(b)):
                pos=np.where(lb[r]!=-100)[0]
                if not len(pos): continue
                lr=logits[r,pos]; tl=lb[r,pos]; tv=lr[np.arange(len(pos)),tl][:,None]
                vc[r]+=int(((lr>tv).sum(1).numpy()>=a.topg).sum())
        out[i:i+len(b)]=vc
    return out
def prf(sn,sa,t):
    tp=(sa>=t).sum();fp=(sn>=t).sum();fn=(sa<t).sum()
    p=tp/(tp+fp) if tp+fp else 0.0;r=tp/(tp+fn) if tp+fn else 0.0
    return p,r,(2*p*r/(p+r) if p+r else 0.0)
# chronological val/test within eval: val=first 30%, test=last 70%
def rep(sn,sa):
    kn,ka=int(0.3*len(sn)),int(0.3*len(sa)); svn,sva,stn,sta=sn[:kn],sa[:ka],sn[kn:],sa[ka:]
    cand=np.unique(np.concatenate([svn,sva]))
    if len(cand)>2000: cand=np.quantile(cand,np.linspace(0,1,2000))
    bt=max(cand,key=lambda t:prf(svn,sva,t)[2]); p,r,f=prf(stn,sta,bt)
    y=np.r_[np.zeros(len(stn)),np.ones(len(sta))]; s=np.r_[stn,sta]
    return dict(precision=round(p*100,1),recall=round(r*100,1),f1=round(f*100,1),
                prauc=round(average_precision_score(y,s)*100,1),rocauc=round(roc_auc_score(y,s)*100,1))
sn,sa=seqscore(np.array(en,dtype=object)),seqscore(np.array(ea,dtype=object))
cm=lambda ws:B.count_matrix([w[4] for w in ws],ve); pcn,pca_=B.pca_scores(cm(train),cm(en),cm(ea))
res={"PCA counts (temporal)":rep(pcn,pca_),"Sequence/LogBERT (temporal)":rep(np.array(sn),np.array(sa))}
json.dump({"meta":{"split":"chronological 60/40","seed":a.seed,"train":len(train),"eval_norm":len(en),"eval_anom":len(ea)},"results":res},open(f"{a.out}/metrics.json","w"),indent=2)
print("\n== CHRONOLOGICAL split ==")
for k,v in res.items(): print(f"{k:28s} F1={v['f1']:5.1f} PR={v['prauc']:5.1f} ROC={v['rocauc']:5.1f}")
