"""Reliability layer: decide when to trust a statute prediction, with guarantees.

Split discipline (no test data is ever used to fit or tune anything):
  dev_a  (first half of dev)  -> fit calibration and the learned reliability estimator
  dev_b  (second half of dev) -> conformal / risk-control calibration (must be untouched by fitting)
  test   (all 13,019 cases)   -> evaluation only

Components
  1. Calibration of the top-1 confidence (temperature scaling vs isotonic), ECE and Brier.
  2. Reliability signals: AUROC for "is the top-1 prediction correct?", including the v1 style
     signals' successors and a learned estimator that combines them.
  3. Guaranteed selective prediction (Accept/Abstain): pick the confidence threshold on dev_b so
     that, with probability >= 1 - delta, the error rate of ACCEPTED predictions is <= alpha
     (Clopper-Pearson upper bound + fixed-sequence testing, i.e. Learn-then-Test).
  4. Conformal statute sets: per-case set of sections with a guaranteed expected miss rate
     (conformal risk control on the false-negative rate).
  5. Dempster-Shafer fusion, fixed (AUROC-based discount, reachable accept rule), compared on
     the same risk-coverage footing.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, RES, load_split  # noqa: E402

SEED = 0
DELTA = 0.10                     # guarantee holds with probability >= 90%
ALPHAS = (0.05, 0.10, 0.20, 0.30)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ calibration
def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def fit_temperature(logits_top1, correct):
    def nll(t):
        p = np.clip(sigmoid(logits_top1 / t), 1e-6, 1 - 1e-6)
        return -np.mean(correct * np.log(p) + (1 - correct) * np.log(1 - p))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


# ------------------------------------------------------------------ selective prediction
def cp_upper(k, n, delta):
    """One-sided Clopper-Pearson upper bound on an error rate with k errors in n."""
    if n == 0:
        return 1.0
    return 1.0 if k == n else float(beta.ppf(1 - delta, k + 1, n - k))


def ltt_threshold(conf, correct, alpha, delta=DELTA):
    """Learn-then-Test: scan thresholds from strict to lenient; stop at the first one whose
    error upper bound exceeds alpha. Returns the most lenient threshold certified, or None."""
    grid = np.unique(np.quantile(conf, np.linspace(0.0, 0.995, 400)))[::-1]
    chosen = None
    for t in grid:
        acc = conf >= t
        n = int(acc.sum())
        if n < 30:
            continue
        k = int((~correct[acc]).sum())
        if cp_upper(k, n, delta) <= alpha:
            chosen = float(t)
        else:
            break
    return chosen


def risk_coverage(conf, correct):
    order = np.argsort(-conf)
    c = correct[order]
    n = len(c)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(1 - c) / np.arange(1, n + 1)
    return cov, risk, float(risk.mean())          # AURC: lower is better


# ------------------------------------------------------------------ conformal sets
def crc_threshold(probs, golds, alpha):
    """Conformal risk control for the false-negative rate of the set {j: p_j >= lam}.
    Guarantees E[FNR on a new case] <= alpha under exchangeability. The bound is on the
    EXPECTATION over calibration draws, so a single test run can land slightly above alpha."""
    n = len(golds)
    lams = np.linspace(1.0, 0.0, 2001)
    gold_idx = [np.array(sorted(g)) for g in golds]

    def fnr(lam):
        return np.mean([1 - np.mean(probs[i, gi] >= lam) for i, gi in enumerate(gold_idx)])

    for lam in lams:                      # FNR decreases as lam decreases: first feasible = largest
        if (n / (n + 1)) * fnr(lam) + 1 / (n + 1) <= alpha:
            return float(lam)
    return 0.0


# ------------------------------------------------------------------ Dempster-Shafer (fixed)
def dst_belief(xs, discounts):
    """Combine sources (each x in [0,1], discount a in [0,1]) on frame {C, I} with Dempster's rule."""
    conflict = np.zeros_like(xs[0])
    mC = np.zeros_like(xs[0]); mI = np.zeros_like(xs[0]); mT = np.ones_like(xs[0])
    for x, a in zip(xs, discounts):
        sC, sI, sT = a * x, a * (1 - x), 1 - a
        k = mC * sI + mI * sC
        norm = np.maximum(1 - k, 1e-9)
        nC = (mC * sC + mC * sT + mT * sC) / norm
        nI = (mI * sI + mI * sT + mT * sI) / norm
        nT = (mT * sT) / norm
        mC, mI, mT = nC, nI, nT
        conflict = np.maximum(conflict, k)
    return mC, mC + mT, mT, conflict


def max_belief(discounts):
    """Highest belief reachable when every source says 'correct' with x = 1."""
    ones = [np.ones(1)] * len(discounts)
    return float(dst_belief(ones, discounts)[0][0])


# ------------------------------------------------------------------ features for the top-1 decision
def top1_features(probs, ev_score, n_words):
    order = np.argsort(-probs, axis=1)
    p1 = probs[np.arange(len(probs)), order[:, 0]]
    p2 = probs[np.arange(len(probs)), order[:, 1]]
    pn = probs / probs.sum(axis=1, keepdims=True)
    entropy = -(pn * np.log(pn + 1e-12)).sum(axis=1)
    return {
        "top1_confidence": p1,
        "margin_top1_top2": p1 - p2,
        "neg_entropy": -entropy,
        "statute_evidence": ev_score,
        "log_case_length": np.log1p(n_words),
    }


def main(model_name="linear"):
    dev, te = load_split("dev"), load_split("test")
    logits = {"dev": np.load(ART / f"{model_name}_logits_dev.npy"), "test": np.load(ART / f"{model_name}_logits_test.npy")}
    ev = {"dev": np.load(ART / f"{model_name}_evidence_dev.npy"), "test": np.load(ART / f"{model_name}_evidence_test.npy")}
    golds = {"dev": list(dev.gold), "test": list(te.gold)}
    words = {"dev": np.array([len(d.split()) for d in dev.doc]), "test": np.array([len(d.split()) for d in te.doc])}

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(dev))
    a_idx, b_idx = np.sort(perm[: len(dev) // 2]), np.sort(perm[len(dev) // 2:])

    def top1(split):
        L = logits[split]
        j = L.argmax(axis=1)
        correct = np.array([j[i] in g for i, g in enumerate(golds[split])])
        return j, L[np.arange(len(L)), j], correct

    _, ldev, cdev = top1("dev")
    _, lte, cte = top1("test")
    out = {"n_dev_a": len(a_idx), "n_dev_b": len(b_idx), "n_test": len(te),
           "top1_accuracy_test": float(cte.mean())}

    # 1. calibration (fit on dev_a, evaluate on test)
    raw_te = sigmoid(lte)
    T = fit_temperature(ldev[a_idx], cdev[a_idx])
    ts_te = sigmoid(lte / T)
    iso = IsotonicRegression(out_of_bounds="clip").fit(sigmoid(ldev[a_idx]), cdev[a_idx])
    iso_te = iso.predict(raw_te)
    out["calibration_test"] = {
        "raw": {"ECE": ece(raw_te, cte), "Brier": float(np.mean((raw_te - cte) ** 2))},
        f"temperature(T={T:.3f})": {"ECE": ece(ts_te, cte), "Brier": float(np.mean((ts_te - cte) ** 2))},
        "isotonic": {"ECE": ece(iso_te, cte), "Brier": float(np.mean((iso_te - cte) ** 2))},
    }

    # 2. reliability signals and learned estimator
    probs = {s: sigmoid(logits[s]) for s in ("dev", "test")}
    F = {s: top1_features(probs[s], ev[s], words[s]) for s in ("dev", "test")}
    names = list(F["dev"])
    out["signal_auroc_test"] = {n: float(roc_auc_score(cte, F["test"][n])) for n in names}
    Xa = np.column_stack([F["dev"][n][a_idx] for n in names])
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    est = LogisticRegression(max_iter=2000).fit((Xa - mu) / sd, cdev[a_idx])
    rel = {s: est.predict_proba((np.column_stack([F[s][n] for n in names]) - mu) / sd)[:, 1] for s in ("dev", "test")}
    out["signal_auroc_test"]["learned_estimator"] = float(roc_auc_score(cte, rel["test"]))
    out["learned_estimator_weights"] = dict(zip(names, map(float, est.coef_[0])))

    # 5. DST, fixed: discounts from dev_a AUROC; x = calibrated confidence and rank-normalised evidence
    ev_rank = lambda v, ref: np.searchsorted(np.sort(ref), v) / len(ref)
    xs_dev = [iso.predict(sigmoid(ldev)), ev_rank(ev["dev"], ev["dev"][a_idx])]
    xs_te = [iso_te, ev_rank(ev["test"], ev["dev"][a_idx])]
    disc = [float(np.clip(2 * (roc_auc_score(cdev[a_idx], x[a_idx]) - 0.5), 0, 1)) for x in xs_dev]
    bel_dev = dst_belief(xs_dev, disc)[0]
    bel_te, pl_te, un_te, k_te = dst_belief(xs_te, disc)
    out["dst"] = {"discounts": disc, "max_reachable_belief": max_belief(disc),
                  "v1_max_reachable_belief(alpha=0.25, 2 sources)": max_belief([0.25, 0.25]),
                  "belief_auroc_test": float(roc_auc_score(cte, bel_te))}

    # 3. guaranteed selective prediction: thresholds chosen on dev_b, evaluated on test
    gates = {"confidence": (sigmoid(ldev), raw_te), "learned_estimator": (rel["dev"], rel["test"]),
             "dst_belief": (bel_dev, bel_te)}
    sel = {}
    curves = {}
    for gname, (sdev, ste) in gates.items():
        cov, risk, aurc = risk_coverage(ste, cte)
        curves[gname] = (cov, risk)
        rows = {"AURC_test": aurc}
        for a in ALPHAS:
            t = ltt_threshold(sdev[b_idx], cdev[b_idx], a)
            if t is None:
                rows[f"alpha={a}"] = {"threshold": None, "coverage": 0.0, "error_on_accepted": None, "guarantee_met": True}
                continue
            acc = ste >= t
            err = float((~cte[acc]).mean()) if acc.any() else None
            rows[f"alpha={a}"] = {"threshold": t, "coverage": float(acc.mean()), "error_on_accepted": err,
                                  "guarantee_met": err is not None and err <= a}
        sel[gname] = rows
    out["selective_prediction_test"] = sel
    out["random_AURC_test"] = float(1 - cte.mean())

    # 4. conformal statute sets: calibrate on dev_b, evaluate on test
    cs = {}
    gb = [golds["dev"][i] for i in b_idx]
    for a in (0.1, 0.2, 0.3):
        lam = crc_threshold(probs["dev"][b_idx], gb, a)
        sets = probs["test"] >= lam
        fnr = np.mean([1 - np.mean(sets[i, sorted(g)]) for i, g in enumerate(golds["test"])])
        cs[f"alpha={a}"] = {"threshold": lam, "test_miss_rate": float(fnr), "avg_set_size": float(sets.sum(1).mean()),
                            "median_set_size": float(np.median(sets.sum(1))), "test_miss_rate_at_or_below_alpha": bool(fnr <= a)}
    out["conformal_sets_test"] = cs

    (RES / f"reliability_{model_name}.json").write_text(json.dumps(out, indent=2))
    np.savez(ART / f"curves_{model_name}.npz", **{f"{k}_cov": v[0] for k, v in curves.items()},
             **{f"{k}_risk": v[1] for k, v in curves.items()})
    return out


if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else "linear")
    print(json.dumps(r, indent=2))
