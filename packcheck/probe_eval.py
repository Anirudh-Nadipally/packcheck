"""Linear probe on frozen CLIP + order-level verification. C chosen via 5-fold train CV; order threshold calibrated on 50% of test photos and evaluated on the remaining 50%."""
import numpy as np, json
from pathlib import Path
import os; os.chdir(Path(__file__).resolve().parent)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
import sys
bb=sys.argv[1] if len(sys.argv)>1 else "clip_vitb32"
def L(s): return np.load(f"features/{bb}_{s}.npy"), np.array(json.load(open(f"features/{bb}_{s}.json")))
Xtr,ytr=L("train"); Xte,yte=L("test"); Xc,yc=L("catalog")
X=np.vstack([Xtr,Xc]); y=np.concatenate([ytr,yc])
cv=StratifiedKFold(5,shuffle=True,random_state=0)
best=None
for C in [1,3,10,30,100]:
    p=cross_val_predict(LogisticRegression(C=C,max_iter=3000),X,y,cv=cv,method="predict_proba")
    cl=np.unique(y); acc=(cl[p.argmax(1)]==y).mean()
    if best is None or acc>best[1]: best=(C,acc,p)
C,cvacc,pcv=best; cl=np.unique(y)
m=LogisticRegression(C=C,max_iter=3000).fit(X,y); pte=m.predict_proba(Xte)
top1=float((cl[pte.argmax(1)]==yte).mean()); top3=float(np.mean([yte[i] in cl[np.argsort(-pte[i])[:3]] for i in range(len(yte))]))
cat={}
for f in Path("../GroceryStoreDataset/dataset/iconic-images-and-descriptions/Packages").rglob("*_Iconic.jpg"): cat[f.parent.name]=f.parent.parent.name
idx={s:i for i,s in enumerate(cl)}
def orders(P,yq,thr,n,err,seed):
    r=np.random.default_rng(seed); by={s:np.where(yq==s)[0] for s in cl}; out=[]
    for _ in range(n):
        k=r.integers(3,9); man=list(r.choice(cl,k,replace=False)); sc=[(s,r.choice(by[s])) for s in man]; kind="clean"
        if r.random()<err:
            pos=r.integers(k); e=man[pos]; c=[s for s in cl if cat[s]==cat[e] and s!=e and s not in man] or [s for s in cl if s not in man]
            sc[pos]=(e,r.choice(by[r.choice(c)])); kind="swap"
        fl=any(P[pi,idx[e]]<thr for e,pi in sc); out.append((kind,fl))
    k=np.array([a for a,_ in out]); f=np.array([b for _,b in out]); return f[k=="clean"].mean() if (k=="clean").any() else None, f[k=="swap"].mean() if (k=="swap").any() else None
from sklearn.model_selection import train_test_split
ical,iev=train_test_split(np.arange(len(yte)),test_size=0.5,stratify=yte,random_state=0)
ytrcv=yte[ical]; Pcv=pte[ical]; yev=yte[iev]; Pev=pte[iev]
res={"backbone":bb+" frozen + logistic regression","threshold_calibrated_on":"50% of test photos (stratified), metrics on the other 50%","C":C,"cv_top1_train":float(cvacc),"test_top1":top1,"test_top3":top3,"n_test":int(len(yte)),"n_skus":len(cl),"order":{}}
for target in [0.02,0.05,0.10]:
    thr=0.0
    for t in np.linspace(0,0.9,181):
        fa,_=orders(Pcv,ytrcv,t,1500,0.0,1)
        if fa<=target: thr=t
    fa,_=orders(Pev,yev,thr,3000,0.0,2); _,sw=orders(Pev,yev,thr,3000,1.0,3)
    res["order"][f"target_fa_{target}"]={"threshold":round(float(thr),3),"test_clean_order_false_alarm":round(float(fa),3),"test_lookalike_swap_caught":round(float(sw),3)}
# per-item confusion: most confused pairs
pred=cl[pte.argmax(1)]; from collections import Counter
res["top_confusions"]=Counter([(a,b) for a,b in zip(yte,pred) if a!=b]).most_common(5)
print(json.dumps(res,indent=1)); json.dump(res,open(f"../results/probe_results_{bb}.json","w"),indent=1,default=str)
