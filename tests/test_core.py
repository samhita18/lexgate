import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ranking_metrics  # noqa: E402
from reliability import cp_upper, crc_threshold, dst_belief, ltt_threshold, max_belief  # noqa: E402


def test_ranking_metrics_simple():
    scores = np.array([[0.9, 0.1, 0.5], [0.1, 0.2, 0.9]])
    golds = [{0}, {1}]
    m = ranking_metrics(scores, golds, ks=(1, 2))
    assert m["Hit@1"] == 0.5          # case 0 right, case 1 wrong
    assert m["Hit@2"] == 1.0
    assert abs(m["MRR"] - (1 + 0.5) / 2) < 1e-9


def test_v1_dst_accept_was_unreachable():
    # two sources discounted to 0.25: best possible belief is 2a - a^2
    assert abs(max_belief([0.25, 0.25]) - 0.4375) < 1e-9
    assert max_belief([0.25, 0.25]) < 0.50


def test_zero_discount_source_is_ignored():
    x = np.array([0.8, 0.3])
    bel_one = dst_belief([x], [0.6])[0]
    bel_two = dst_belief([x, np.array([0.0, 1.0])], [0.6, 0.0])[0]
    assert np.allclose(bel_one, bel_two)


def test_clopper_pearson_is_conservative():
    assert cp_upper(10, 100, 0.1) > 0.10
    assert cp_upper(0, 1000, 0.1) < 0.01


def test_ltt_threshold_controls_error():
    rng = np.random.default_rng(0)
    conf = rng.uniform(size=20000)
    correct = rng.uniform(size=20000) < conf      # perfectly calibrated
    t = ltt_threshold(conf, correct, alpha=0.2)
    assert t is not None
    assert (~correct[conf >= t]).mean() <= 0.2


def test_crc_sets_cover_gold():
    rng = np.random.default_rng(0)
    probs = rng.uniform(size=(500, 10))
    golds = [{int(np.argmax(p))} for p in probs]   # gold is always the top label
    lam = crc_threshold(probs, golds, alpha=0.1)
    miss = np.mean([probs[i, list(g)].max() < lam for i, g in enumerate(golds)])
    assert miss <= 0.1
