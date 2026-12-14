"""Final evaluation tables and figures on the full IL-TUR LSI test set (13,019 cases)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, RES, load_split, multihot, ranking_metrics, statute_names  # noqa: E402

KEYS = ["Hit@1", "Hit@5", "Hit@10", "Recall@5", "Recall@10", "P@5", "MRR"]


def main():
    dev, tr, te = load_split("dev"), load_split("train"), load_split("test")
    names = statute_names()
    L = {s: np.load(ART / f"linear_logits_{s}.npy") for s in ("dev", "test")}
    P = {s: 1 / (1 + np.exp(-L[s])) for s in L}
    Ydev, Yte = multihot(dev.gold), multihot(te.gold)

    rows = {}
    prior = multihot(tr.gold).mean(0)
    rows["Frequency prior (ignores text), full test"] = ranking_metrics(np.tile(prior, (len(te), 1)), te.gold)
    base = json.loads((RES / "baselines.json").read_text())["v1_prototype_test_sample_n200"]
    rows["v1 prototype classifier (200-case sample)"] = base["classifier_baseline"]
    rows["v1 prototype + DST re-ranking (200-case sample)"] = base["dst_reranking"]
    rows["v2 TF-IDF + linear, full test"] = ranking_metrics(L["test"], te.gold)

    # multi-label F1 with one global threshold chosen on dev
    grid = np.linspace(0.05, 0.6, 56)
    f1s = [f1_score(Ydev, P["dev"] >= t, average="micro", zero_division=0) for t in grid]
    t = float(grid[int(np.argmax(f1s))])
    pred = P["test"] >= t
    f1 = {"threshold_from_dev": t,
          "micro_F1": float(f1_score(Yte, pred, average="micro", zero_division=0)),
          "macro_F1": float(f1_score(Yte, pred, average="macro", zero_division=0)),
          "avg_predicted_per_case": float(pred.sum(1).mean())}

    # per-section F1 for the most frequent sections
    freq = Yte.mean(0)
    per = []
    for j in np.argsort(-freq)[:15]:
        per.append({"section": names[j], "test_share": float(freq[j]),
                    "F1": float(f1_score(Yte[:, j], pred[:, j], zero_division=0))})

    out = {"ranking": rows, "multilabel_f1_test": f1, "top15_sections": per}
    (RES / "main_results.json").write_text(json.dumps(out, indent=2))

    md = ["| System | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
    for k, r in rows.items():
        md.append(f"| {k} | " + " | ".join(f"{r[m]:.3f}" if m in r else "–" for m in KEYS) + " |")
    (RES / "main_results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps(f1, indent=2))

    # risk-coverage figure
    c = np.load(ART / "curves_linear.npz")
    fig, ax = plt.subplots(figsize=(6, 4))
    for g, lab in (("confidence", "Top-1 confidence"), ("learned_estimator", "Learned reliability estimator"),
                   ("dst_belief", "Dempster-Shafer belief (fixed)")):
        ax.plot(c[f"{g}_cov"], c[f"{g}_risk"], label=lab, lw=1.6)
    top1_acc = np.mean([L["test"][i].argmax() in g for i, g in enumerate(te.gold)])
    ax.axhline(1 - top1_acc, color="grey", ls="--", lw=1, label="No abstention")
    ax.set_xlabel("Coverage (share of cases auto-accepted)")
    ax.set_ylabel("Error rate on accepted cases")
    ax.set_title("Risk-coverage, IL-TUR LSI full test (n=13,019)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.4); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "risk_coverage.png", dpi=160)


if __name__ == "__main__":
    main()
