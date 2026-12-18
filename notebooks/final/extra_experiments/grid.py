from harness import *
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, AdaBoostClassifier, VotingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
R = RANDOM_STATE
NUM_NO_RATIO = [c for c in NUMERIC if c not in RATIOS]
CAT_SMALL = ["payment_type", "commercial_zone", "document_series", "customer_since_year"]
C = {}
for c in [0.003, 0.01, 0.03, 0.1]:
    C[f"LR C={c}"] = (make_pipeline(LogisticRegression(C=c, max_iter=3000)), None)
C["LR C=0.01 log"] = (make_pipeline(LogisticRegression(C=0.01, max_iter=3000), log_amounts=True), None)
C["LR C=0.1 log"] = (make_pipeline(LogisticRegression(C=0.1, max_iter=3000), log_amounts=True), None)
C["LR L1 C=0.05"] = (make_pipeline(LogisticRegression(C=0.05, l1_ratio=1, solver="liblinear", max_iter=3000)), None)
for leaf in [5, 10, 20, 40]:
    for mf in ["sqrt", 0.3]:
        C[f"RF leaf={leaf} mf={mf}"] = (make_pipeline(RandomForestClassifier(n_estimators=1000, min_samples_leaf=leaf, max_features=mf, n_jobs=-1, random_state=R)), None)
C["RF leaf=10 balanced"] = (make_pipeline(RandomForestClassifier(n_estimators=1000, min_samples_leaf=10, class_weight="balanced_subsample", n_jobs=-1, random_state=R)), None)
C["RF leaf=10 depth=8"] = (make_pipeline(RandomForestClassifier(n_estimators=1000, min_samples_leaf=10, max_depth=8, n_jobs=-1, random_state=R)), None)
C["RF leaf=10 maxsamp=0.5"] = (make_pipeline(RandomForestClassifier(n_estimators=1000, min_samples_leaf=10, max_samples=0.5, n_jobs=-1, random_state=R)), None)
C["RF leaf=10 small cats"] = (make_pipeline(RandomForestClassifier(n_estimators=1000, min_samples_leaf=10, n_jobs=-1, random_state=R), categorical=CAT_SMALL), None)
C["RF leaf=10 no ratios"] = (make_pipeline(RandomForestClassifier(n_estimators=1000, min_samples_leaf=10, n_jobs=-1, random_state=R), numeric=NUM_NO_RATIO), None)
for leaf in [5, 10, 20]:
    C[f"ET leaf={leaf}"] = (make_pipeline(ExtraTreesClassifier(n_estimators=1000, min_samples_leaf=leaf, max_features=0.5, n_jobs=-1, random_state=R)), None)
for lr, d in [(0.05, 2), (0.05, 3), (0.02, 3)]:
    C[f"GB lr={lr} d={d}"] = (make_pipeline(GradientBoostingClassifier(n_estimators=300, learning_rate=lr, max_depth=d, subsample=0.8, min_samples_leaf=20, random_state=R)), None)
for lr, leaf in [(0.03, 20), (0.03, 50), (0.05, 50)]:
    C[f"HGB lr={lr} leaf={leaf}"] = (make_pipeline(HistGradientBoostingClassifier(learning_rate=lr, max_iter=300, max_leaf_nodes=15, min_samples_leaf=leaf, l2_regularization=1.0, random_state=R)), None)
C["AdaBoost 300 lr=0.5"] = (make_pipeline(AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=R)), None)
C["SVC C=1"] = (make_pipeline(SVC(C=1, probability=True, random_state=R)), None)
C["SVC C=0.3"] = (make_pipeline(SVC(C=0.3, probability=True, random_state=R)), None)
C["MLP 128 a=10 k40"] = (make_pipeline(MLPClassifier((128,), alpha=10.0, early_stopping=True, max_iter=1000, random_state=R), selector=SelectKBest(f_classif, k=40)), None)
C["MLP 32 a=1"] = (make_pipeline(MLPClassifier((32,), alpha=1.0, early_stopping=True, max_iter=1000, random_state=R)), None)
C["KNN k=75 dist"] = (make_pipeline(KNeighborsClassifier(75, weights="distance"), selector=SelectKBest(f_classif, k=20)), None)
# recency weighting (half-life in years)
for hl in [3, 5]:
    C[f"RF leaf=10 decay{hl}y"] = (make_pipeline(RandomForestClassifier(n_estimators=1000, min_samples_leaf=10, n_jobs=-1, random_state=R)), hl)
    C[f"LR C=0.01 decay{hl}y"] = (make_pipeline(LogisticRegression(C=0.01, max_iter=3000)), hl)
# soft voting
rf = RandomForestClassifier(n_estimators=1000, min_samples_leaf=10, n_jobs=-1, random_state=R)
lr = LogisticRegression(C=0.01, max_iter=3000)
hgb = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=R)
C["Soft RF+LR"] = (make_pipeline(VotingClassifier([("rf", rf), ("lr", lr)], voting="soft")), None)
C["Soft RF+HGB"] = (make_pipeline(VotingClassifier([("rf", rf), ("hgb", hgb)], voting="soft")), None)
C["Soft RF+LR+HGB"] = (make_pipeline(VotingClassifier([("rf", rf), ("lr", lr), ("hgb", hgb)], voting="soft")), None)

only = sys.argv[1:] 
rows, store = [], {}
for name, (pipe, hl) in C.items():
    if only and not any(o in name for o in only): continue
    row, oof, ph, pt = run(name, pipe, hl)
    rows.append(row); store[name] = dict(oof=oof, ph=ph, pt=pt, thr=row["cv_thr"])
    pd.DataFrame(rows).to_csv("extra_experiments/results/grid_results.csv", index=False)
    pickle.dump(store, open("data/processed/grid_store.pkl", "wb"))
