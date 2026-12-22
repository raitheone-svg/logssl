"""Dump table-ready P/R/F1/PR-AUC/ROC-AUC (mean +/- std over seeds) for HDFS and
BGL under the canonical run_bgl_v2 protocol. HDFS recomputed from run2 score
arrays; BGL read from run_bgl_v2 metrics.json. Usage: python src/finalize_tables.py"""
import json, random, numpy as np
import data as D, baselines as B
from sklearn.metrics import roc_auc_score, average_precision_score
def prf(n,a,t):
    tp=(a>=t).sum();fp=(n>=t).sum();fn=(a<t).sum()
    p=tp/(tp+fp) if tp+fp else 0.0;r=tp/(tp+fn) if tp+fn else 0.0
    return p,r,(2*p*r/(p+r) if p+r else 0.0)
def full(sn,sa,seed):
    rg=np.random.default_rng(seed);pn=rg.permutation(len(sn));pa=rg.permutation(len(sa))
    kn,ka=int(0.3*len(sn)),int(0.3*len(sa));vn,tn=pn[:kn],pn[kn:];va,ta=pa[:ka],pa[ka:]
    svn,sva,stn,sta=sn[vn],sa[va],sn[tn],sa[ta];cand=np.unique(np.concatenate([svn,sva]))
    if len(cand)>2000:cand=np.quantile(cand,np.linspace(0,1,2000))
    bt=max(cand,key=lambda t:prf(svn,sva,t)[2]);p,r,f=prf(stn,sta,bt)
    y=np.r_[np.zeros(len(stn)),np.ones(len(sta))];s=np.r_[stn,sta]
    return [p*100,r*100,f*100,average_precision_score(y,s)*100,roc_auc_score(y,s)*100]
def vf1(sn,sa,seed):
    rg=np.random.default_rng(seed);pn=rg.permutation(len(sn));pa=rg.permutation(len(sa))
    kn,ka=int(0.3*len(sn)),int(0.3*len(sa));svn,sva=sn[pn[:kn]],sa[pa[:ka]]
    cand=np.unique(np.concatenate([svn,sva]))
    if len(cand)>2000:cand=np.quantile(cand,np.linspace(0,1,2000))
    return max(prf(svn,sva,t)[2] for t in cand)
def show(title,rows):
    print(f"\n== {title} ==")
    for n,M in rows.items():
        M=np.array(M);m=M.mean(0);s=M.std(0)
        print(n+": "+"  ".join(f"{c} {m[i]:.2f}±{s[i]:.2f}" for i,c in enumerate(["P","R","F1","PR","ROC"])))
zc=lambda x,m,s:(x-m)/(s+1e-6);GI=[2,3,4,6,8].index(8)
tr0=D.read_sessions("data/hdfs/hdfs_train");tn=D.read_sessions("data/hdfs/hdfs_test_normal");ta=D.read_sessions("data/hdfs/hdfs_test_abnormal")
ve=sorted({e for s in (tr0+tn+ta) for e in s});Xn,Xa=B.count_matrix(tn,ve),B.count_matrix(ta,ve)
H={"PCA counts":[],"Isolation Forest":[],"STE sequence (viol+dist)":[],"STE + counts (fused)":[]}
for d,seed in zip(["results_cs_hdfs","results_cs_hdfs_s1","results_cs_hdfs_s2"],[0,1,2]):
    tr=tr0[:];random.Random(seed).shuffle(tr);nv=max(1,int(0.2*len(tr)));vt,trn=tr[:nv],tr[nv:]
    Xtr=B.count_matrix(trn,ve);pn,pa=B.pca_scores(Xtr,Xn,Xa);ifn,ifa=B.iforest_scores(Xtr,Xn,Xa,seed=seed)
    L=lambda n:np.load(f"{d}/{n}");cv,nv_,av=L("viol_cal.npy")[:,GI],L("viol_normal.npy")[:,GI],L("viol_abnormal.npy")[:,GI]
    cd,nd,ad=L("dist_cal.npy"),L("dist_normal.npy"),L("dist_abnormal.npy")
    sn=zc(nv_,cv.mean(),cv.std())+zc(nd,cd.mean(),cd.std());sa=zc(av,cv.mean(),cv.std())+zc(ad,cd.mean(),cd.std())
    H["PCA counts"].append(full(pn,pa,seed));H["Isolation Forest"].append(full(ifn,ifa,seed));H["STE sequence (viol+dist)"].append(full(sn,sa,seed))
    zsn,zsa=zc(sn,sn.mean(),sn.std()),zc(sa,sn.mean(),sn.std());zpn,zpa=zc(pn,pn.mean(),pn.std()),zc(pa,pn.mean(),pn.std())
    bw=max(np.round(np.linspace(0,1,11),2),key=lambda w:vf1(w*zsn+(1-w)*zpn,w*zsa+(1-w)*zpa,seed))
    H["STE + counts (fused)"].append(full(bw*zsn+(1-bw)*zpn,bw*zsa+(1-bw)*zpa,seed))
show("HDFS (3 seeds)",H)
Bm={}
for d in ["results_bglv2_cs_s0","results_bglv2_cs_s1","results_bglv2_cs_s2"]:
    res=json.load(open(f"{d}/metrics.json"))["results"]
    for k,v in res.items():
        key="STE + counts (fused)" if k.startswith("STE+counts fused") else k
        Bm.setdefault(key,[]).append([v["precision"],v["recall"],v["f1"],v["prauc"],v["rocauc"]])
show("BGL (3 seeds)",Bm)
