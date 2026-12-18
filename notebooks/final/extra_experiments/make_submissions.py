"""Write the five candidate files V11-V15 from the probabilities saved by robust.py.

Each model is refit on all clean training rows (inside harness.run) and cut at the threshold
chosen on the out-of-fold probabilities of the development rows.
"""
import pickle
from harness import *

store = pickle.load(open("data/processed/robust_store.pkl", "rb"))
picks = {"11": "LR C=0.01 log", "12": "RF leaf=20", "13": "SVC C=1 log",
         "14": "Soft RF20+ET+LRlog", "15": "Stack RF20+LRlog+HGB"}
for version, name in picks.items():
    pred = (store[name]["pt"] >= store[name]["thr"]).astype(int)
    build_submission(test_clean["ID"], pred, sample).to_csv(
        f"results/submissions/candidates/ML_Group_16_Version{version}.csv", index=False)
    print(version, name, "threshold", store[name]["thr"])
