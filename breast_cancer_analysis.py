import os
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve, precision_recall_curve, classification_report)
from sklearn.inspection import permutation_importance
import sklearn, scipy

# Folder output untuk gambar (dibuat otomatis agar tidak error saat savefig)
os.makedirs("fig", exist_ok=True)

R = {}
SEED = 42
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C1, C2 = "#1F4E79", "#C0504D"

data = load_breast_cancer(as_frame=True)
X = data.data.copy()
y = 1 - data.target            # 1 = malignant (positif), 0 = benign
R["n"], R["p"] = X.shape
R["n_mal"], R["n_ben"] = int(y.sum()), int((1-y).sum())
R["missing"] = int(X.isna().sum().sum()); R["dups"] = int(X.duplicated().sum())
R["sklearn"], R["pandas"], R["numpy"], R["scipy"] = sklearn.__version__, pd.__version__, np.__version__, scipy.__version__
R["mpl"], R["sns"] = matplotlib.__version__, sns.__version__
desc = X.describe().T
R["desc_mean"] = desc.loc[[c for c in X.columns if c.startswith("mean")], ["mean","std","min","max"]].round(3).to_dict("index")

# --- EDA figures
fig, ax = plt.subplots(figsize=(4.2,3.2))
ax.bar(["Benign","Malignant"], [R["n_ben"], R["n_mal"]], color=[C1, C2])
for i,v in enumerate([R["n_ben"], R["n_mal"]]): ax.text(i, v+5, f"{v} ({v/R['n']*100:.1f}%)", ha="center")
ax.set_ylabel("Jumlah pasien"); ax.set_ylim(0, 430); plt.tight_layout(); plt.savefig("fig/f1_kelas.png"); plt.close()

feats = ["mean radius","mean texture","mean perimeter","mean area","mean smoothness","mean concavity","mean concave points","mean symmetry"]
fig, axes = plt.subplots(2,4, figsize=(10,4.6))
for a,f in zip(axes.ravel(), feats):
    a.hist(X.loc[y==0,f], bins=25, alpha=.65, color=C1, label="Benign")
    a.hist(X.loc[y==1,f], bins=25, alpha=.65, color=C2, label="Malignant")
    a.set_title(f, fontsize=9); a.set_yticks([])
axes[0,0].legend(fontsize=7); plt.tight_layout(); plt.savefig("fig/f2_dist.png"); plt.close()

mean_cols = [c for c in X.columns if c.startswith("mean")]
fig, ax = plt.subplots(figsize=(6.2,5))
sns.heatmap(X[mean_cols].corr(), cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size":6}, cbar_kws={"shrink":.8}, ax=ax)
plt.xticks(rotation=60, ha="right", fontsize=7); plt.yticks(fontsize=7); plt.tight_layout(); plt.savefig("fig/f3_corr.png"); plt.close()

corr_t = X.corrwith(y).sort_values(key=abs, ascending=False)
R["top_corr"] = corr_t.head(8).round(3).to_dict()
fig, ax = plt.subplots(figsize=(6,3.6))
t = corr_t.head(10)[::-1]
ax.barh(t.index, t.values, color=[C2 if v>0 else C1 for v in t.values]); ax.set_xlabel("Korelasi Pearson dengan label (1 = malignant)")
plt.tight_layout(); plt.savefig("fig/f4_corr_target.png"); plt.close()

# high-correlation pairs
cm = X.corr().abs(); up = cm.where(np.triu(np.ones(cm.shape),1).astype(bool))
pairs = up.stack().sort_values(ascending=False)
R["n_pairs_90"] = int((pairs>0.9).sum()); R["top_pairs"] = [(a,b,round(v,3)) for (a,b),v in pairs.head(4).items()]
# outliers (IQR) on mean features
q1,q3 = X.quantile(.25), X.quantile(.75); iqr=q3-q1
out = ((X < q1-1.5*iqr)|(X > q3+1.5*iqr)).sum()
R["outlier_rows_any"] = int(((X < q1-1.5*iqr)|(X > q3+1.5*iqr)).any(axis=1).sum())
R["outlier_top"] = out.sort_values(ascending=False).head(5).to_dict()
# stat test
from scipy.stats import mannwhitneyu
R["mw_p_max_top"] = float(max(mannwhitneyu(X.loc[y==1,f], X.loc[y==0,f]).pvalue for f in corr_t.head(8).index))
R["group_means"] = {f:(round(X.loc[y==0,f].mean(),2), round(X.loc[y==1,f].mean(),2)) for f in ["mean radius","mean area","mean concave points","mean texture","mean smoothness"]}

# --- split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
R["split"] = dict(tr=len(Xtr), te=len(Xte), tr_mal=int(ytr.sum()), te_mal=int(yte.sum()))
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)

models = {
 "Logistic Regression": Pipeline([("sc",StandardScaler()),("m",LogisticRegression(max_iter=5000, random_state=SEED))]),
 "KNN": Pipeline([("sc",StandardScaler()),("m",KNeighborsClassifier())]),
 "SVM (RBF)": Pipeline([("sc",StandardScaler()),("m",SVC(probability=True, random_state=SEED))]),
 "Decision Tree": Pipeline([("m",DecisionTreeClassifier(random_state=SEED))]),
 "Random Forest": Pipeline([("m",RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1))]),
}
scoring = {"acc":"accuracy","prec":"precision","rec":"recall","f1":"f1","auc":"roc_auc"}
base = {}
for n,m in models.items():
    cv = cross_validate(m, Xtr, ytr, cv=skf, scoring=scoring, return_train_score=False)
    base[n] = {k:(float(cv["test_"+k].mean()), float(cv["test_"+k].std())) for k in scoring}
R["cv_base"] = base

grids = {
 "Logistic Regression": {"m__C":[0.01,0.1,1,10,100]},
 "KNN": {"m__n_neighbors":[3,5,7,9,11,15], "m__weights":["uniform","distance"]},
 "SVM (RBF)": {"m__C":[0.1,1,10,100], "m__gamma":["scale",0.01,0.001]},
 "Decision Tree": {"m__max_depth":[3,4,5,7,None], "m__min_samples_leaf":[1,3,5,10]},
 "Random Forest": {"m__max_depth":[None,5,10], "m__min_samples_leaf":[1,2,4], "m__max_features":["sqrt","log2"]},
}
tuned, best_params, cvtuned = {}, {}, {}
for n,m in models.items():
    gs = GridSearchCV(m, grids[n], cv=skf, scoring="f1", n_jobs=1, refit=True).fit(Xtr, ytr)
    tuned[n] = gs.best_estimator_; best_params[n] = {k.replace("m__",""):v for k,v in gs.best_params_.items()}
    cvtuned[n] = {"grid_f1":float(gs.best_score_)}
    cv = cross_validate(gs.best_estimator_, Xtr, ytr, cv=skf, scoring=scoring)
    cvtuned[n].update({k:(float(cv["test_"+k].mean()), float(cv["test_"+k].std())) for k in scoring})
R["best_params"] = {k:{a:(b if not isinstance(b,(np.integer,np.floating)) else b.item()) for a,b in v.items()} for k,v in best_params.items()}
R["cv_tuned"] = cvtuned

# --- test eval
test = {}; probs = {}
for n,m in tuned.items():
    pr = m.predict_proba(Xtr.iloc[:0] if False else Xte)[:,1]; pd_ = (pr>=.5).astype(int); probs[n]=pr
    ptr = m.predict(Xtr)
    test[n] = dict(acc=accuracy_score(yte,pd_), prec=precision_score(yte,pd_), rec=recall_score(yte,pd_), f1=f1_score(yte,pd_),
                   auc=roc_auc_score(yte,pr), ap=average_precision_score(yte,pr), train_acc=accuracy_score(ytr,ptr), train_f1=f1_score(ytr,ptr),
                   cm=confusion_matrix(yte,pd_).tolist())
R["test"] = test
best = max(test, key=lambda k:(round(cvtuned[k]["f1"][0],6), test[k]["auc"]))
R["best_by_cv"] = best
best_test_name = max(test, key=lambda k:test[k]["f1"]); R["best_by_test_f1"] = best_test_name

# comparison figure (CV F1 tuned)
fig, ax = plt.subplots(figsize=(6.4,3.4))
names = list(models); vals=[cvtuned[n]["f1"][0] for n in names]; tv=[test[n]["f1"] for n in names]
x=np.arange(len(names)); ax.bar(x-.2, vals, .4, label="CV 5-fold (train)", color=C1); ax.bar(x+.2, tv, .4, label="Test", color=C2)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, fontsize=8); ax.set_ylim(.88,1.0); ax.set_ylabel("F1-score"); ax.legend(fontsize=8)
for i,(a,b) in enumerate(zip(vals,tv)): ax.text(i-.2,a+.002,f"{a:.3f}",ha="center",fontsize=6.5); ax.text(i+.2,b+.002,f"{b:.3f}",ha="center",fontsize=6.5)
plt.tight_layout(); plt.savefig("fig/f5_model_compare.png"); plt.close()

# ROC & PR for all
fig, axes = plt.subplots(1,2, figsize=(9,3.8))
for n in names:
    fpr,tpr,_ = roc_curve(yte, probs[n]); axes[0].plot(fpr,tpr,label=f"{n} (AUC={test[n]['auc']:.3f})")
    p,r,_ = precision_recall_curve(yte, probs[n]); axes[1].plot(r,p,label=f"{n} (AP={test[n]['ap']:.3f})")
axes[0].plot([0,1],[0,1],"k--",lw=.8); axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate"); axes[0].set_title("Kurva ROC (data uji)",fontsize=10)
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Kurva Precision-Recall (data uji)",fontsize=10)
axes[0].legend(fontsize=6.5, loc="lower right"); axes[1].legend(fontsize=6.5, loc="lower left"); axes[1].set_ylim(.85,1.01)
plt.tight_layout(); plt.savefig("fig/f6_roc_pr.png"); plt.close()

# confusion matrices for chosen final model (decided below) and best RF
final = best
R["final"] = final
cmx = np.array(test[final]["cm"])
fig, ax = plt.subplots(figsize=(3.8,3.4))
sns.heatmap(cmx, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["Benign","Malignant"], yticklabels=["Benign","Malignant"], ax=ax, annot_kws={"size":14})
ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title(f"Confusion matrix – {final}", fontsize=9); plt.tight_layout(); plt.savefig("fig/f7_cm.png"); plt.close()

# CV vs train vs test gap
R["gap"] = {n:{"train_f1":test[n]["train_f1"], "cv_f1":cvtuned[n]["f1"][0], "test_f1":test[n]["f1"]} for n in names}

# misclassified cases of final
pf = (probs[final]>=.5).astype(int); wrong = Xte.index[pf!=yte.values]
R["wrong"] = [{"idx":int(i),"true":int(yte.loc[i]),"p_mal":round(float(probs[final][list(Xte.index).index(i)]),3),"mean_radius":round(float(Xte.loc[i,"mean radius"]),2),"mean_concave_points":round(float(Xte.loc[i,"mean concave points"]),4)} for i in wrong]

# threshold analysis for final model
th=[]
for t in [0.5,0.4,0.3,0.2,0.1]:
    pt=(probs[final]>=t).astype(int); c=confusion_matrix(yte,pt)
    th.append(dict(t=t,fn=int(c[1,0]),fp=int(c[0,1]),rec=recall_score(yte,pt),prec=precision_score(yte,pt)))
R["threshold"]=th

# permutation importance on final (test)
pi = permutation_importance(tuned[final], Xte, yte, scoring="f1", n_repeats=30, random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
R["perm_top"] = imp.head(8).round(4).to_dict()
fig, ax = plt.subplots(figsize=(6,3.6)); t=imp.head(10)[::-1]
ax.barh(t.index, t.values, xerr=pd.Series(pi.importances_std,index=X.columns)[t.index].values, color=C1); ax.set_xlabel("Penurunan F1 saat fitur diacak (permutation importance)")
plt.tight_layout(); plt.savefig("fig/f8_perm.png"); plt.close()
# RF feature importance for reference
rf = tuned["Random Forest"].named_steps["m"]; rfi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
R["rf_top"] = rfi.head(6).round(4).to_dict()

# repeated stratified CV on full data for final model robustness (without tuning leakage note)
from sklearn.model_selection import RepeatedStratifiedKFold
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
rr = cross_validate(tuned[final], X, y, cv=rcv, scoring=scoring)
R["rep_cv"] = {k:(float(rr["test_"+k].mean()), float(rr["test_"+k].std())) for k in scoring}

json.dump(R, open("results.json","w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))