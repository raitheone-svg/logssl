import argparse, random, numpy as np
import data as D, baselines as B
from sklearn.metrics import roc_auc_score, average_precision_score
ap=argparse.ArgumentParser(); ap.add_argument("--dirs",nargs="+",required=True)
ap.add_argument("--seeds",nargs="+",type=int,required=True); ap.add_argument("--data",default="../data/hdfs"); ap.add_argument("--topg",type=int,default=8); a=ap.parse_args()
GI=[2,3,4,6,8].index(a.topg); zc=lambda x,m,s:(x-m)/(s+1e-6)
def prf(n,a_,t):
    tp=(a_>=t).sum();fp=(n>=t).sum();fn=(a_<t).sum();p=tp/(tp+fp) if tp+fp else 0.0;r=tp/(tp+fn) if tp+fn else 0.0
    return p,r,(2*p*r/(p+r) if p+r else 0.0)
tr0=D.read_sessions(f"{a.data}/hdfs_train");te_n=D.read_sessions(f"{a.data}/hdfs_test_normal");te_a=D.read_sessions(f"{a.data}/hdfs_test_abnormal")
ve=sorted({e for s in (tr0+te_n+te_a) for e in s}); Xn,Xa=B.count_matrix(te_n,ve),B.count_matrix(te_a,ve); agg={}
for d,seed in zip(a.dirs,a.seeds):
    tr=tr0[:]; random.Random(seed).shuffle(tr); nval=max(1,int(0.2*len(tr))); val_tr,train_tr=tr[:nval],tr[nval:]
    Xtr=B.count_matrix(train_tr,ve); pca_n,pca_a=B.pca_scores(Xtr,Xn,Xa); if_n,if_a=B.iforest_scores(Xtr,Xn,Xa,seed=seed)
    L=lambda n:np.load(f"{d}/{n}"); cv,nv,av=L("viol_cal.npy")[:,GI],L("viol_normal.npy")[:,GI],L("viol_abnormal.npy")[:,GI]
    cd,nd,ad=L("dist_cal.npy"),L("dist_normal.npy"),L("dist_abnormal.npy")
    seq_n=zc(nv,cv.mean(),cv.std())+zc(nd,cd.mean(),cd.std()); seq_a=zc(av,cv.mean(),cv.std())+zc(ad,cd.mean(),cd.std())
    rg=np.random.default_rng(seed); pn=rg.permutation(len(te_n)); pa=rg.permutation(len(te_a))
    kn,ka=int(0.3*len(te_n)),int(0.3*len(te_a)); vn,tn_=pn[:kn],pn[kn:]; va,ta=pa[:ka],pa[ka:]
    def rep(sn,sa):
        svn,sva=sn[vn],sa[va]; stn,sta=sn[tn_],sa[ta]; cand=np.unique(np.concatenate([svn,sva]))
        if len(cand)>2000: cand=np.quantile(cand,np.linspace(0,1,2000))
        bt=max(cand,key=lambda t:prf(svn,sva,t)[2]); p,r,f=prf(stn,sta,bt)
        y=np.r_[np.zeros(len(stn)),np.ones(len(sta))]; s=np.r_[stn,sta]
        return dict(f1=f*100,prauc=average_precision_score(y,s)*100,rocauc=roc_auc_score(y,s)*100)
    def vf1(sn,sa):
        svn,sva=sn[vn],sa[va]; cand=np.unique(np.concatenate([svn,sva]))
        if len(cand)>2000: cand=np.quantile(cand,np.linspace(0,1,2000))
        return max(prf(svn,sva,t)[2] for t in cand)
    row={"PCA (counts)":rep(pca_n,pca_a),"IsolationForest":rep(if_n,if_a),"STE sequence (viol+dist)":rep(seq_n,seq_a)}
    zsn,zsa=zc(seq_n,seq_n.mean(),seq_n.std()),zc(seq_a,seq_n.mean(),seq_n.std()); zpn,zpa=zc(pca_n,pca_n.mean(),pca_n.std()),zc(pca_a,pca_n.mean(),pca_n.std())
    bw,bvf=0.0,-1
    for w in np.round(np.linspace(0,1,11),2):
        v=vf1(w*zsn+(1-w)*zpn,w*zsa+(1-w)*zpa)
        if v>bvf: bvf,bw=v,float(w)
    row[f"STE+counts fused (val-w)"]={**rep(bw*zsn+(1-bw)*zpn,bw*zsa+(1-bw)*zpa),"w":bw}
    for k,v in row.items(): agg.setdefault(k,[]).append(v)
print(f"HDFS canonical (topg={a.topg}, val-selected w), {len(a.seeds)} seeds")
for k,rows in agg.items():
    f=np.array([r['f1'] for r in rows]);pr=np.array([r['prauc'] for r in rows]);ro=np.array([r['rocauc'] for r in rows])
    ex=f"  w={[r.get('w') for r in rows]}" if 'fused' in k else ""
    print(f"{k:28s} F1 {f.mean():5.2f}±{f.std():4.2f}  PR {pr.mean():5.2f}  ROC {ro.mean():5.2f}{ex}")
