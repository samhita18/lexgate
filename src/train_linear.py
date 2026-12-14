"""Base classifier: TF-IDF (word 1-2 grams, full case text) + one logistic regression per IPC section.

Trains on ALL 42,750 training cases and reads the whole case (no 512-token truncation).
Saves per-section probabilities for dev and test, plus the vectoriser and coefficients
(used later for the evidence trace).
"""
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import ART, N_LABELS, clean, load_split, multihot, ranking_metrics  # noqa: E402

C = 4.0


def fit_one(X, y, j):
    m = LogisticRegression(C=C, solver="liblinear")
    m.fit(X, y)
    return j, m.coef_[0].astype(np.float32), float(m.intercept_[0])


def main():
    t0 = time.time()
    tr, dev, te = load_split("train"), load_split("dev"), load_split("test")
    vec = TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=3, max_df=0.9,
                          max_features=300_000, sublinear_tf=True, dtype=np.float32)
    Xtr = vec.fit_transform(tr.doc)
    Xdev, Xte = vec.transform(dev.doc), vec.transform(te.doc)
    for X in (Xtr, Xdev, Xte):          # canonical CSR so workers never need to write to shared memory
        X.sum_duplicates(); X.sort_indices()
    print(f"tf-idf {Xtr.shape} in {time.time() - t0:.0f}s", flush=True)

    Y = multihot(tr.gold)
    res = Parallel(n_jobs=2, verbose=5)(delayed(fit_one)(Xtr, Y[:, j], j) for j in range(N_LABELS))
    res.sort()
    W = np.stack([r[1] for r in res], axis=1)          # (features, 100)
    b = np.array([r[2] for r in res], dtype=np.float32)

    for name, X in (("dev", Xdev), ("test", Xte)):
        logits = np.asarray(X @ W) + b
        np.save(ART / f"linear_logits_{name}.npy", logits.astype(np.float32))
    with open(ART / "linear_model.pkl", "wb") as f:
        pickle.dump({"vectorizer": vec, "W": W, "b": b, "C": C}, f)

    logits = np.load(ART / "linear_logits_test.npy")
    m = ranking_metrics(logits, te.gold)
    print("TEST", {k: round(v, 4) for k, v in m.items() if k in ("Hit@1", "Hit@5", "Hit@10", "Recall@10", "MRR")})
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
