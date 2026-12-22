"""LogBERT baseline under the IDENTICAL protocol (Guo et al., IJCNN 2021).
Template+position Transformer (no count/time embeddings), trained with
Masked-Log-Key Prediction (MLKP = MTM) + Volume-of-Hypersphere Minimisation (VHM);
detection = masked-prediction violation count (true key outside model's top-g).
Reuses the shared windows cache and the same seed-based 30/70 val/test split as
run_bgl_v2.py, so the LogBERT row is directly comparable. Also re-reports PCA on
the same split as a same-protocol sanity check.
Usage (from repo root): python src/run_logbert.py --cache data/bgl/bgl_cache.npz --out results_logbert_s0 --seed 0 --time_budget 1000000
"""
import os, json, time, random, argparse, pickle
import numpy as np, torch
from sklearn.metrics import average_precision_score, roc_auc_score
import model as M, baselines as B
PAD,MASK,CLS,N_SPECIAL=0,1,2,3; T0=time.time()
ap=argparse.ArgumentParser()
ap.add_argument("--cache",required=True); ap.add_argument("--out",required=True)
ap.add_argument("--win",type=int,default=100); ap.add_argument("--max_len",type=int,default=100)
ap.add_argument("--d_model",type=int,default=128); ap.add_argument("--layers",type=int,default=2)
ap.add_argument("--heads",type=int,default=4); ap.add_argument("--target_epochs",type=int,default=8)
ap.add_argument("--batch",type=int,default=128); ap.add_argument("--lr",type=float,default=1e-3)
ap.add_argument("--mask_ratio",type=float,default=0.25); ap.add_argument("--topg",type=int,default=8)
ap.add_argument("--lam_vhm",type=float,default=0.1); ap.add_argument("--seed",type=int,default=0)
ap.add_argument("--train_cap",type=int,default=5000); ap.add_argument("--eval_cap",type=int,default=6000)
ap.add_argument("--time_budget",type=float,default=1e9)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.set_num_threads(max(1,os.cpu_count() or 1)); rng=random.Random(a.seed); dev="cpu"

wc=os.path.join(os.path.dirname(a.cache),f"windows_w{a.win}.pkl")
W=pickle.load(open(wc,"rb")); wins,V,ve=W["wins"],W["V"],W["ve"]   # reuse shared cache
normal=[w for w in wins if w[3]==0]; anom=[w for w in wins if w[3]==1]; rng.shuffle(normal)
ntr=min(a.train_cap,int(0.6*len(normal))); train=normal[:ntr]; rest=normal[ntr:]
ncal=max(4,int(0.1*len(train))); CAL=train[:ncal]; TRX=train[ncal:]
eval_norm=rest[:a.eval_cap]; eval_anom=anom[:a.eval_cap] if a.eval_cap else anom

def pad(items):
    L=a.max_len+1; n=len(items); tok=np.zeros((n,L),np.int64); attn=np.zeros((n,L),np.bool_)
    for i,(ids,cn,tb,lb,raw) in enumerate(items):
        m=len(ids); tok[i,0]=CLS; tok[i,1:1+m]=ids; attn[i,1+m:]=True
    return tok,attn
# LogBERT backbone: template + position only (no count/time) -> use_time=False, zero counts
net=M.LogEncoder(V,a.max_len,d_model=a.d_model,nhead=a.heads,nlayers=a.layers,use_time=False).to(dev)
opt=torch.optim.Adam(net.parameters(),lr=a.lr)
center=torch.zeros(a.d_model)
def fwd(tok,attn):
    z=torch.zeros_like(tok)  # count buckets all 0 -> constant count embedding
    return net(tok,z,attn)
def train_step(batch):
    global center
    tok,attn=pad(batch); masked=tok.copy(); lb=np.full_like(tok,-100)
    for i in range(tok.shape[0]):
        valid=[j for j in range(1,tok.shape[1]) if not attn[i,j]]
        if not valid: continue
        k=max(1,int(a.mask_ratio*len(valid))); rng.shuffle(valid)
        for j in valid[:k]: lb[i,j]=tok[i,j]; masked[i,j]=MASK
    tt=torch.from_numpy(masked); aa=torch.from_numpy(attn); yy=torch.from_numpy(lb)
    h,cls=fwd(tt,aa)
    loss=torch.nn.functional.cross_entropy(net.mtm_logits(h).view(-1,V),yy.view(-1),ignore_index=-100)
    center=(0.9*center+0.1*cls.detach().mean(0))  # EMA hypersphere centre
    loss=loss+a.lam_vhm*((cls-center.detach())**2).sum(1).mean()   # VHM
    opt.zero_grad(); loss.backward(); opt.step(); return float(loss)
net.train()
for ep in range(a.target_epochs):
    if time.time()-T0>a.time_budget: break
    rng.shuffle(TRX); tot=0;nb=0
    for i in range(0,len(TRX),a.batch):
        b=TRX[i:i+a.batch]
        if len(b)<4: continue
        tot+=train_step(b); nb+=1
    print(f"epoch {ep+1}/{a.target_epochs} loss={tot/max(nb,1):.4f} elapsed={time.time()-T0:.0f}s",flush=True)

@torch.no_grad()
def score(items):
    net.eval(); viol=np.zeros(len(items))
    for i in range(0,len(items),128):
        b=items[i:i+128]; tok,attn=pad(b); vc=np.zeros(len(b))
        for pas_ in range(2):
            mt=tok.copy(); lb=np.full_like(tok,-100)
            for r in range(len(b)):
                valid=[j for j in range(1,tok.shape[1]) if not attn[r,j]]; rng.shuffle(valid)
                for j in valid[pas_::2]: lb[r,j]=tok[r,j]; mt[r,j]=MASK
            logits=net.mtm_logits(fwd(torch.from_numpy(mt),torch.from_numpy(attn))[0])
            for r in range(len(b)):
                pos=np.where(lb[r]!=-100)[0]
                if not len(pos): continue
                lr=logits[r,pos]; tl=lb[r,pos]; truev=lr[np.arange(len(pos)),tl][:,None]
                vc[r]+=int(((lr>truev).sum(1).numpy()>=a.topg).sum())
        viol[i:i+len(b)]=vc
    return viol
lv_n=score(eval_norm); lv_a=score(eval_anom)

def prf(sn,sa,t):
    tp=(sa>=t).sum();fp=(sn>=t).sum();fn=(sa<t).sum()
    p=tp/(tp+fp) if tp+fp else 0.0;r=tp/(tp+fn) if tp+fn else 0.0
    return p,r,(2*p*r/(p+r) if p+r else 0.0)
rg=np.random.default_rng(a.seed); pn=rg.permutation(len(eval_norm)); pa=rg.permutation(len(eval_anom))
kn,ka=int(0.3*len(eval_norm)),int(0.3*len(eval_anom)); vn,tn=pn[:kn],pn[kn:]; va,ta=pa[:ka],pa[ka:]
def report(sn,sa):
    svn,sva,stn,sta=sn[vn],sa[va],sn[tn],sa[ta]; cand=np.unique(np.concatenate([svn,sva]))
    if len(cand)>2000: cand=np.quantile(cand,np.linspace(0,1,2000))
    bt=max(cand,key=lambda t:prf(svn,sva,t)[2]); p,r,f=prf(stn,sta,bt)
    y=np.r_[np.zeros(len(stn)),np.ones(len(sta))]; s=np.r_[stn,sta]
    return dict(precision=round(p*100,1),recall=round(r*100,1),f1=round(f*100,1),
                prauc=round(average_precision_score(y,s)*100,1),rocauc=round(roc_auc_score(y,s)*100,1))
res={"LogBERT (MLKP+VHM)":report(lv_n,lv_a)}
cm=lambda ws:B.count_matrix([w[4] for w in ws],ve); Xtr,Xn,Xa=cm(TRX),cm(eval_norm),cm(eval_anom)
pcn,pca_=B.pca_scores(Xtr,Xn,Xa); res["PCA counts (same split)"]=report(pcn,pca_)
json.dump({"meta":{"model":"LogBERT","seed":a.seed,"train":len(TRX),"eval_norm":len(eval_norm),
                   "eval_anom":len(eval_anom),"test_norm":len(tn),"test_anom":len(ta)},"results":res},
          open(f"{a.out}/metrics.json","w"),indent=2)
print("\n== LogBERT (same protocol) ==")
for k,v in res.items(): print(f"{k:28s} P={v['precision']:5.1f} R={v['recall']:5.1f} F1={v['f1']:5.1f} PR={v['prauc']:5.1f} ROC={v['rocauc']:5.1f}")
