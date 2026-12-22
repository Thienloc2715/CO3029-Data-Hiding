"""Supplemental CPU baseline, not the model used for the Kaggle submission.
Uses only labeled train rows for fitting. Test metadata is not used.
Run: python audit/baseline_oof.py train.csv
"""
import argparse, html, json, math, re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn import __version__ as sklearn_version

ROOT=Path(__file__).resolve().parent
def titlekey(x):
    return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",html.unescape(x)).casefold()))
def doikey(x):
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)","",x.casefold()).strip()

def groups(d):
    p=list(range(len(d)))
    def find(i):
        while p[i]!=i:
            p[i]=p[p[i]];i=p[i]
        return i
    for values in (d.title.map(titlekey),d.doi.map(doikey)):
        seen={}
        for i,v in enumerate(values):
            if not v: continue
            if v in seen: p[find(i)]=find(seen[v])
            else: seen[v]=i
    return np.array([find(i) for i in range(len(d))])

def features(a,b):
    matrices_a=[]; matrices_b=[]
    for field,kwargs,w in (
        ("title",dict(ngram_range=(1,2),min_df=2,sublinear_tf=True,stop_words="english"),1),
        ("title",dict(analyzer="char_wb",ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=60000),.7),
        ("authors",dict(tokenizer=lambda s:[x.strip() for x in s.split(",") if x.strip()],token_pattern=None,min_df=2,lowercase=False),.5)):
        tf=TfidfVectorizer(**kwargs).fit(a[field])
        matrices_a.append(w*tf.transform(a[field]));matrices_b.append(w*tf.transform(b[field]))
    oh=OneHotEncoder(handle_unknown="ignore").fit(a[["venue","year"]])
    matrices_a.append(oh.transform(a[["venue","year"]]));matrices_b.append(oh.transform(b[["venue","year"]]))
    def dense(d):
        return np.c_[d.authors.eq("").values,d.doi.str.contains("semanticscholar",case=False).values,d.title.str.len().values/100]
    matrices_a.append(sp.csr_matrix(dense(a)));matrices_b.append(sp.csr_matrix(dense(b)))
    return sp.hstack(matrices_a).tocsr(),sp.hstack(matrices_b).tocsr(),matrices_a[0].shape[1]+matrices_a[1].shape[1]

def metric(ids,p,y):
    mask=p>0; n=(y>1).sum()
    if not mask.any() or n==0:return [0.,0.,0.]
    order=np.lexsort((ids[mask].astype(str),-p[mask]))
    labels=y[mask][order];w=1/np.log2(np.arange(2,len(labels)+2))
    q=(w*(labels-1)/4).sum()/w.sum();r=(labels>1).sum()/n
    return [2*q*r/(q+r) if q+r else 0.,q,r]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("train");args=ap.parse_args()
    d=pd.read_csv(args.train)
    assert len(d)==2494 and d.id.is_unique and set(d.Label)=={1,2,3,4,5}
    for c in ["title","authors","doi","venue"]:
        d[c]=d[c].fillna("").astype(str)
    d.title=d.title.map(html.unescape)
    y=d.Label.to_numpy(); gains=(y-1)/4;g=groups(d)
    results=[];allp=[];case_results=[]
    for seed in [42,7,2026]:
        cv=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
        oof=np.zeros((len(d),5)); folds=np.full(len(d),-1); base=np.zeros(len(d))
        for fold,(a,b) in enumerate(cv.split(d,d.venue+"_"+d.Label.astype(str),g)):
            assert not set(g[a])&set(g[b])
            fit=d.iloc[a]; score=d.iloc[b];xa,xb,title_cols=features(fit,score)
            lr=LogisticRegression(C=2,max_iter=3000).fit(xa,y[a],sample_weight=np.where(fit.venue=="iclp",.35,1.))
            oof[b]=lr.predict_proba(xb);folds[b]=fold
            for case_id in [490,577]:
                loc=np.where(score.id.to_numpy()==case_id)[0]
                if len(loc):
                    row=xb[loc]
                    masked=sp.hstack([sp.csr_matrix((len(loc),title_cols)),row[:,title_cols:]]).tocsr()
                    before=lr.predict_proba(row)[0];after=lr.predict_proba(masked)[0]
                    case_results.append(dict(id=case_id,seed=seed,gain=float(before@np.arange(5)/4),gain_no_title=float(after@np.arange(5)/4),p_relevant=float(1-before[0]),p_no_title=float(1-after[0])))
            priors=fit.assign(gain=gains[a]).groupby("venue").gain.mean()
            base[b]=score.venue.map(priors).fillna(gains[a].mean())
            ev=b[d.venue.iloc[b].to_numpy()!="iclp"];eg=oof@np.arange(5)/4
            for name,vals in [("venue_prior",base),("tfidf_lr",eg)]:
                for t in ([.20] if name=="venue_prior" else [.15,.20,.25,.30]):
                    p=np.where(vals[ev]>t,1+9*vals[ev],0)
                    hm,q,r=metric(d.id.to_numpy()[ev],p,y[ev])
                    results.append(dict(seed=seed,fold=fold,model=name,threshold=t,HM=hm,Q=q,R=r,selected=int((p>0).sum()),n=len(ev)))
        assert (folds>=0).all()
        allp.append(oof)
    rr=pd.DataFrame(results);rr.to_csv(ROOT/"baseline_fold_metrics.csv",index=False)
    summary=rr.groupby(["model","threshold"])[["HM","Q","R"]].agg(["mean","std"])
    print(summary.round(5));print("groups",len(set(g)),"sklearn",sklearn_version)
    p=np.mean(allp,axis=0);eg=p@np.arange(5)/4
    out=pd.DataFrame({"id":d.id,"venue":d.venue,"Label":y,"expected_gain":eg,"p_relevant":1-p[:,0],"priority":np.where(eg>.20,1+9*eg,0)})
    out.to_csv(ROOT/"baseline_oof.csv",index=False)
    out["title"]=d.title
    missed=out[(out.venue!="iclp")&(out.Label>=4)&(out.priority==0)].sort_values(["Label","expected_gain"],ascending=[False,True])
    wrong=out[(out.venue!="iclp")&(out.Label==1)&(out.priority>0)].sort_values("priority",ascending=False)
    for z in [missed.head(4),wrong.head(4)]: print(z.to_string(index=False))
    pd.DataFrame(case_results).to_csv(ROOT/"baseline_cases.csv",index=False)
    print(pd.DataFrame(case_results).to_string(index=False))
    print("fold sizes",rr[rr.model=="venue_prior"].n.tolist())
if __name__=="__main__":main()
