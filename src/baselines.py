"""Baselines that do not need a trained text model.

1. Frequency prior: rank sections by how often they occur in TRAINING cases (ignores the case text).
2. Reported v1 prototype numbers (200-case test sample) for reference only.
"""
import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import N_LABELS, RES, load_split, multihot, ranking_metrics  # noqa: E402


def main():
    tr, te = load_split("train"), load_split("test")
    prior = multihot(tr.gold).mean(axis=0)                 # P(section) in training data
    scores = np.tile(prior, (len(te), 1))
    m = ranking_metrics(scores, te.gold)
    out = {"frequency_prior_full_test": m,
           "v1_prototype_test_sample_n200": {
               "classifier_baseline": {"Hit@1": 0.1650, "Hit@5": 0.5850, "Hit@10": 0.7300, "Recall@10": 0.3467, "MRR": 0.3403},
               "dst_reranking": {"Hit@1": 0.1950, "Hit@5": 0.6350, "Hit@10": 0.7700, "Recall@10": 0.3939, "MRR": 0.3709}}}
    (RES / "baselines.json").write_text(json.dumps(out, indent=2))
    print({k: round(v, 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
