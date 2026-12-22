"""Improved, resumable anomaly scoring using the trained encoder.
Per session we mask every position once (two disjoint passes, ~50% context
each) and record: (1) viol = number of masked positions whose true template is
NOT in the model's top-g predictions (LogBERT/DeepLog-style surprise, sensitive
to single anomalous events); (2) maxnll = worst per-position negative
log-likelihood. These complement the one-class distance already saved.
"""
import os, sys, json, time, argparse, random
import numpy as np, torch
import data as D, model as M
from utils import pick_device, evaluate_scores

T0=time.time()
def log(*a): print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
ap=argparse.ArgumentParser()
ap.add_argument("--data",default="../data/hdfs"); ap.add_argument("--out",default="../results")
ap.add_argument("--max_len",type=int,default=50); ap.add_argument("--topg",type=int,default=8)
ap.add_argument("--budget",type=float,default=150); ap.add_argument("--chunk",type=int,default=20000)
ap.add_argument("--seed",type=int,default=0); ap.add_argument("--eval_only",type=int,default=0)
a=ap.parse_args(); torch.set_num_threads(3); dev=pick_device()
rng=random.Random(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

tr=D.read_sessions(f"{a.data}/hdfs_train"); te_n=D.read_sessions(f"{a.data}/hdfs_test_normal")
te_a=D.read_sessions(f"{a.data}/hdfs_test_abnormal")
tok2idx,V=D.build_vocab(tr,te_n,te_a)
r2=random.Random(a.seed); r2.shuffle(tr); nval=max(1,int(0.2*len(tr))); val_tr=tr[:nval]
net=M.LogEncoder(V,a.max_len,d_model=128,nhead=4,nlayers=2).to(dev)
net.load_state_dict(torch.load(f"{a.out}/ckpt.pt",map_location=dev)["model"]); net.eval()

def enc_all(ss):
    o=[D.encode(s,tok2idx,a.max_len) for s in ss]; return [x[0] for x in o],[x[1] for x in o]

ST=f"{a.out}/state2.json"
state=json.load(open(ST)) if os.path.exists(ST) else {"cal":0,"normal":0,"abnormal":0}
def save(): json.dump(state,open(ST,"w"))
def budget_left(): return a.budget-(time.time()-T0)

@torch.no_grad()
def score_chunk(sess, viol, mxnll, start, n):
    sub=sess[start:start+n]; ids,cnt=enc_all(sub); bs=256
    for i in range(0,len(ids),bs):
        ib=ids[i:i+bs]; cb=cnt[i:i+bs]
        tok,cbk,attn=D.pad_batch(ib,cb,a.max_len)
        B=len(ib)
        vcount=np.zeros(B); mnll=np.zeros(B)
        # two disjoint masking passes covering all valid positions
        for pas_ in range(2):
            mtok=tok.copy(); labels=np.full_like(tok,-100)
            for r in range(B):
                valid=[j for j in range(1,tok.shape[1]) if not attn[r,j]]
                rng.shuffle(valid)
                half=valid[pas_::2]
                for j in half:
                    labels[r,j]=tok[r,j]; mtok[r,j]=D.MASK
            tt=torch.from_numpy(mtok).to(dev); cc=torch.from_numpy(cbk).to(dev); aa=torch.from_numpy(attn).to(dev)
            h,_=net(tt,cc,aa); logits=net.mtm_logits(h)
            logp=torch.log_softmax(logits,-1)
            topg=logits.topk(a.topg,dim=-1).indices.cpu().numpy()
            logp=logp.cpu().numpy()
            for r in range(B):
                pos=np.where(labels[r]!=-100)[0]
                for j in pos:
                    tl=labels[r,j]
                    if tl not in topg[r,j]: vcount[r]+=1
                    nll=-logp[r,j,tl]
                    if nll>mnll[r]: mnll[r]=nll
        viol[start+i:start+i+B]=vcount; mxnll[start+i:start+i+B]=mnll

def mm(name,total):
    p=f"{a.out}/{name}"
    return np.load(p,mmap_mode="r+") if os.path.exists(p) else np.lib.format.open_memmap(p,mode="w+",dtype=np.float64,shape=(total,))

if not a.eval_only:
    for name,sess in [("cal",val_tr),("normal",te_n),("abnormal",te_a)]:
        total=len(sess); v=mm(f"s_viol_{name}.npy",total); x=mm(f"s_maxnll_{name}.npy",total)
        while state[name]<total:
            if budget_left()<15: log("budget reached, exiting (resume later)"); save(); sys.exit(0)
            s=state[name]; n=min(a.chunk,total-s); score_chunk(sess,v,x,s,n)
            v.flush(); x.flush(); state[name]=s+n; save(); log(f"{name}: {state[name]}/{total}")

# ---- evaluate (requires all done) ----
if all(state[k]>= l for k,l in [("cal",len(val_tr)),("normal",len(te_n)),("abnormal",len(te_a))]):
    L=lambda n: np.load(f"{a.out}/{n}")
    out=json.load(open(f"{a.out}/metrics.json"))
    res=out["results"]
    dist_n=L("s_dist_normal.npy"); dist_a=L("s_dist_abnormal.npy")
    for key,fn in [("Ours (viol)", "s_viol"), ("Ours (maxNLL)","s_maxnll")]:
        n=L(f"{fn}_normal.npy"); ab=L(f"{fn}_abnormal.npy")
        res[f"{key}"]=evaluate_scores(n,ab,seed=a.seed)
    # fuse viol + standardized dist
    cv=L("s_viol_cal.npy"); cd=L("s_dist_cal.npy")
    zc=lambda arr,m,s:(arr-m)/(s+1e-6)
    vm,vs=cv.mean(),cv.std(); dm,ds=cd.mean(),cd.std()
    fn_=zc(L("s_viol_normal.npy"),vm,vs)+zc(dist_n,dm,ds)
    fa_=zc(L("s_viol_abnormal.npy"),vm,vs)+zc(dist_a,dm,ds)
    res["Ours (viol+dist)"]=evaluate_scores(fn_,fa_,seed=a.seed)
    json.dump(out,open(f"{a.out}/metrics.json","w"),indent=2)
    with open(f"{a.out}/summary.txt","w") as fh:
        fh.write(f"{'method':22s} {'P%':>7} {'R%':>7} {'F1%':>7}\n")
        for k,val in res.items():
            fh.write(f"{k:22s} {val['precision']*100:7.2f} {val['recall']*100:7.2f} {val['f1']*100:7.2f}\n")
    print(open(f"{a.out}/summary.txt").read()); log("rescore eval written")
