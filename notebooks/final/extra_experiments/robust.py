from harness import *
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
R = RANDOM_STATE
def rf(leaf=20, seed=R, n=1000): return RandomForestClassifier(n_estimators=n, min_samples_leaf=leaf, n_jobs=-1, random_state=seed)
lr = lambda: LogisticRegression(C=0.01, max_iter=3000)
hgb = lambda: HistGradientBoostingClassifier(learning_rate=0.03, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=R)
et = lambda: ExtraTreesClassifier(n_estimators=1000, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=R)
C = {
 "LR C=0.01 log": make_pipeline(lr(), log_amounts=True),
 "RF leaf=20": make_pipeline(rf(20)),
 "RF leaf=10 2000t": make_pipeline(rf(10, n=2000)),
 "ET leaf=20": make_pipeline(et()),
 "SVC C=1 log": make_pipeline(SVC(C=1, probability=True, random_state=R), log_amounts=True),
 "Soft RF20+LRlog": make_pipeline(VotingClassifier([("rf", rf(20)), ("lr", lr())], voting="soft"), log_amounts=True),
 "Soft RF20+LRlog+HGB": make_pipeline(VotingClassifier([("rf", rf(20)), ("lr", lr()), ("hgb", hgb())], voting="soft"), log_amounts=True),
 "Soft RF20+ET+LRlog": make_pipeline(VotingClassifier([("rf", rf(20)), ("et", et()), ("lr", lr())], voting="soft"), log_amounts=True),
 "Stack RF20+LRlog+HGB": make_pipeline(StackingClassifier([("rf", rf(20)), ("lr", lr()), ("hgb", hgb())], final_estimator=LogisticRegression(), cv=StratifiedKFold(5, shuffle=True, random_state=R)), log_amounts=True),
}
rows, store = [], {}
for name, pipe in C.items():
    row, oof, ph, pt = run(name, pipe)
    # second check: 5 time folds on ALL clean train, threshold fixed from the dev CV
    cv5 = TimeSeriesSplit(n_splits=5, gap=rows_in_90_days(train_clean.purchase_date), test_size=650)
    f = []
    for tr, va in cv5.split(X_all):
        p = clone(pipe).fit(X_all.iloc[tr], y_all.iloc[tr]).predict_proba(X_all.iloc[va])[:, 1]
        f.append(f1_score(y_all.iloc[va], p >= row["cv_thr"]))
    row["cv5_all_f1"] = np.mean(f); row["cv5_all_last2"] = np.mean(f[-2:]); row["cv5_folds"] = np.round(f, 3).tolist()
    print(name, row["cv5_all_f1"], f, flush=True)
    rows.append(row); store[name] = dict(oof=oof, ph=ph, pt=pt, thr=row["cv_thr"])
    pd.DataFrame(rows).to_csv("extra_experiments/results/robust_results.csv", index=False)
    pickle.dump(store, open("data/processed/robust_store.pkl", "wb"))
# seed stability of RF
for s in [1, 2, 3, 4]:
    p = clone(make_pipeline(rf(20, seed=s))).fit(X_dev, y_dev).predict_proba(X_ho)[:, 1]
    print("RF20 seed", s, round(f1_score(y_ho, p >= 0.44), 4), round(roc_auc_score(y_ho, p), 4))
