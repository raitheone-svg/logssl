"""Improved, resumable v2 pipeline: deeper encoder + rank-based per-event
violation score (tunable g, chosen on val). One unmasked forward (distance) +
two disjoint masked passes (violation ranks, max-NLL) per session.
Call repeatedly until results_v2/run.done appears."""
import os, sys, json, time, random, argparse
import numpy as np, torch
import data as D, model as M
from utils import pick_device, evaluate_scores
import baselines as B

T0=time.time()
def log(*a): print(f"[{time.time()-T0:6.1f}s]",*a,flush=True)
ap=argparse.ArgumentParser()
ap.add_argument("--data",default="../data/hdfs"); ap.add_argument("--out",default="../results_v2")
ap.add_argument("--max_len",type=int,default=50); ap.add_argument("--d_model",type=int,default=128)
ap.add_argument("--layers",type=int,default=3); ap.add_argument("--heads",type=int,default=4)
ap.add_argument("--epochs",type=int,default=25); ap.add_argument("--batch",type=int,default=128)
ap.add_argument("--lr",type=float,default=1e-3); ap.add_argument("--mask_ratio",type=float,default=0.25)
ap.add_argument("--lam_scl",type=float,default=0.5); ap.add_argument("--seed",type=int,default=0)
ap.add_argument("--budget",type=float,default=150); ap.add_argument("--chunk",type=int,default=20000)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(3)
dev=pick_device(); GLIST=[2,3,4,6,8]
def bl(): return a.budget-(time.time()-T0)
ST=f"{a.out}/state.json"; CK=f"{a.out}/ckpt.pt"
state=json.load(open(ST)) if os.path.exists(ST) else {"phase":"train","epochs_done":0,"splits":{"cal":0,"normal":0,"abnormal":0}}
def save(): json.dump(state,open(ST,"w"),indent=2)

tr=D.read_sessions(f"{a.data}/hdfs_train"); te_n=D.read_sessions(f"{a.data}/hdfs_test_normal"); te_a=D.read_sessions(f"{a.data}/hdfs_test_abnormal")
tok2idx,V=D.build_vocab(tr,te_n,te_a)
rng=random.Random(a.seed); rng.shuffle(tr); nval=max(1,int(0.2*len(tr))); val_tr,train_tr=tr[:nval],tr[nval:]
def enc_all(ss):
    o=[D.encode(s,tok2idx,a.max_len) for s in ss]; return [x[0] for x in o],[x[1] for x in o]
def mk(ib,cb):
    t,c,at=D.pad_batch(ib,cb,a.max_len); return torch.from_numpy(t).to(dev),torch.from_numpy(c).to(dev),torch.from_numpy(at).to(dev)
net=M.LogEncoder(V,a.max_len,d_model=a.d_model,nhead=a.heads,nlayers=a.layers).to(dev)
if os.path.exists(CK): net.load_state_dict(torch.load(CK,map_location=dev)["model"])

def mtm_loss(ib,cb):
    t,c,at=D.pad_batch(ib,cb,a.max_len); mt,lb=D.span_mask(t,at,a.mask_ratio,rng=rng)
    tt=torch.from_numpy(mt).to(dev);cc=torch.from_numpy(c).to(dev);aa=torch.from_numpy(at).to(dev);yy=torch.from_numpy(lb).to(dev)
    h,_=net(tt,cc,aa); return torch.nn.functional.cross_entropy(net.mtm_logits(h).view(-1,V),yy.view(-1),ignore_index=-100)
def scl_loss(ib,cb):
    v1=[D.augment(s,c,a.mask_ratio,rng=rng) for s,c in zip(ib,cb)]; v2=[D.augment(s,c,a.mask_ratio,rng=rng) for s,c in zip(ib,cb)]
    t1,c1,a1=mk([x[0] for x in v1],[x[1] for x in v1]); t2,c2,a2=mk([x[0] for x in v2],[x[1] for x in v2])
    _,z1=net(t1,c1,a1); _,z2=net(t2,c2,a2); return M.nt_xent(net.project(z1),net.project(z2))

if state["phase"]=="train":
    tri,trc=enc_all(train_tr); opt=torch.optim.Adam(net.parameters(),lr=a.lr); order=list(range(len(tri)))
    while state["epochs_done"]<a.epochs:
        if bl()<45: log("budget -> save & exit"); save(); sys.exit(0)
        net.train(); rng.shuffle(order); el=0;nb=0
        for i in range(0,len(order),a.batch):
            idx=order[i:i+a.batch]; ib=[tri[k] for k in idx]; cb=[trc[k] for k in idx]
            if len(ib)<4: continue
            opt.zero_grad(); loss=mtm_loss(ib,cb)+a.lam_scl*scl_loss(ib,cb); loss.backward(); opt.step(); el+=loss.item();nb+=1
        state["epochs_done"]+=1; torch.save({"model":net.state_dict()},CK); save(); log(f"epoch {state['epochs_done']}/{a.epochs} loss={el/max(nb,1):.4f}")
    ci,cc=enc_all(train_tr); net.eval(); E=[]
    with torch.no_grad():
        for i in range(0,len(ci),256):
            t,c,at=mk(ci[i:i+256],cc[i:i+256]); _,cl=net(t,c,at); E.append(cl.cpu().numpy())
    np.save(f"{a.out}/center.npy",np.concatenate(E,0).mean(0)); state["phase"]="score"; save(); log("trained; center saved")

center=np.load(f"{a.out}/center.npy")
def mm(n,t): p=f"{a.out}/{n}"; return np.load(p,mmap_mode="r+") if os.path.exists(p) else np.lib.format.open_memmap(p,mode="w+",dtype=np.float64,shape=(t,))

@torch.no_grad()
def score_chunk(sess,dist,maxnll,violg,start,n):
    net.eval(); sub=sess[start:start+n]; ids,cnt=enc_all(sub); bs=256
    for i in range(0,len(ids),bs):
        ib=ids[i:i+bs]; cb=cnt[i:i+bs]; Bn=len(ib)
        t,c,at=mk(ib,cb); _,cls=net(t,c,at); dist[start+i:start+i+Bn]=((cls.cpu().numpy()-center)**2).sum(1)
        tok,cbk,attn=D.pad_batch(ib,cb,a.max_len)
        vg=np.zeros((Bn,len(GLIST))); mn=np.zeros(Bn)
        for pas_ in range(2):
            mt=tok.copy(); lb=np.full_like(tok,-100)
            for r in range(Bn):
                valid=[j for j in range(1,tok.shape[1]) if not attn[r,j]]; rng.shuffle(valid)
                for j in valid[pas_::2]: lb[r,j]=tok[r,j]; mt[r,j]=D.MASK
            tt=torch.from_numpy(mt).to(dev);ccc=torch.from_numpy(cbk).to(dev);aa=torch.from_numpy(attn).to(dev)
            logits=net.mtm_logits(net(tt,ccc,aa)[0])
            # rank of true token = number of tokens with higher logit
            lp=torch.log_softmax(logits,-1)
            for r in range(Bn):
                pos=np.where(lb[r]!=-100)[0]
                if not len(pos): continue
                lr=logits[r,pos]; tl=lb[r,pos]
                truelog=lr[np.arange(len(pos)),tl]
                ranks=(lr> truelog[:,None]).sum(1).cpu().numpy()  # 0=top1
                for gi,g in enumerate(GLIST): vg[r,gi]+=int((ranks>=g).sum())
                nll=(-lp[r,pos,tl]).cpu().numpy(); mn[r]=max(mn[r],float(nll.max()))
        maxnll[start+i:start+i+Bn]=mn; violg[start+i:start+i+Bn,:]=vg

if state["phase"]=="score":
    for name,sess in [("cal",val_tr),("normal",te_n),("abnormal",te_a)]:
        tot=len(sess); dist=mm(f"dist_{name}.npy",tot); mxn=mm(f"maxnll_{name}.npy",tot)
        vp=f"{a.out}/viol_{name}.npy"
        violg=np.load(vp,mmap_mode="r+") if os.path.exists(vp) else np.lib.format.open_memmap(vp,mode="w+",dtype=np.float64,shape=(tot,len(GLIST)))
        while state["splits"][name]<tot:
            if bl()<15: log("budget -> save & exit"); save(); sys.exit(0)
            s=state["splits"][name]; n=min(a.chunk,tot-s); score_chunk(sess,dist,mxn,violg,s,n)
            dist.flush();mxn.flush();violg.flush(); state["splits"][name]=s+n; save(); log(f"{name}: {s+n}/{tot}")
    state["phase"]="metrics"; save(); log("scoring done")

if state["phase"]=="metrics":
    L=lambda n: np.load(f"{a.out}/{n}")
    vn=L("viol_normal.npy"); va=L("viol_abnormal.npy"); vc=L("viol_cal.npy")
    dn=L("dist_normal.npy"); da=L("dist_abnormal.npy"); dc=L("dist_cal.npy")
    res={}
    # choose g by best F1 on the val portion handled inside evaluate_scores for each g
    bestg=None; bestf1=-1
    for gi,g in enumerate(GLIST):
        r=evaluate_scores(vn[:,gi],va[:,gi],seed=a.seed)
        res[f"Ours viol(g={g})"]=r
        if r["f1"]>bestf1: bestf1=r["f1"]; bestg=gi
    g=GLIST[bestg]
    # fuse best viol + standardized distance
    zc=lambda x,m,s:(x-m)/(s+1e-6)
    vm,vs=vc[:,bestg].mean(),vc[:,bestg].std(); dm,ds=dc.mean(),dc.std()
    res[f"Ours viol(g={g})+dist"]=evaluate_scores(zc(vn[:,bestg],vm,vs)+zc(dn,dm,ds), zc(va[:,bestg],vm,vs)+zc(da,dm,ds), seed=a.seed)
    res["Ours maxNLL"]=evaluate_scores(L("maxnll_normal.npy"),L("maxnll_abnormal.npy"),seed=a.seed)
    ve=sorted({e for s in (tr+te_n+te_a) for e in s})
    Xtr=B.count_matrix(train_tr,ve);Xn=B.count_matrix(te_n,ve);Xa=B.count_matrix(te_a,ve)
    pn,pa=B.pca_scores(Xtr,Xn,Xa); res["PCA"]=evaluate_scores(pn,pa,seed=a.seed)
    fn_,fa=B.iforest_scores(Xtr,Xn,Xa,seed=a.seed); res["IsolationForest"]=evaluate_scores(fn_,fa,seed=a.seed)
    meta=dict(dataset="HDFS (public, non-licensed)",model=f"{a.layers}L d{a.d_model} ml{a.max_len}",epochs=a.epochs,best_g=g,device=dev,
              params_k=round(sum(p.numel() for p in net.parameters())/1e3,1))
    json.dump({"meta":meta,"results":res},open(f"{a.out}/metrics.json","w"),indent=2)
    with open(f"{a.out}/summary.txt","w") as fh:
        fh.write(f"{'method':22s} {'P%':>7} {'R%':>7} {'F1%':>7}\n")
        for k,v in res.items(): fh.write(f"{k:22s} {v['precision']*100:7.2f} {v['recall']*100:7.2f} {v['f1']*100:7.2f}\n")
    state["phase"]="done"; save(); print(open(f"{a.out}/summary.txt").read()); log("metrics written")
if state["phase"]=="done": open(f"{a.out}/run.done","w").write("DONE\n"); log("DONE")
