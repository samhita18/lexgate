"""Shared data loading and ranking metrics for LexGate."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"          # IL-TUR lsi/*.parquet (not redistributed: gated, CC BY-NC-SA 4.0)
ART = ROOT / "artifacts"      # model outputs (score matrices)
RES = ROOT / "results"        # metrics tables and figures
for d in (ART, RES):
    d.mkdir(exist_ok=True)

N_LABELS = 100


def load_split(split: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"{split}-00000-of-00001.parquet")
    df["doc"] = [" ".join(t) for t in df.text]
    if split != "statutes":
        df["gold"] = [set(int(x) for x in l) for l in df.labels]
    return df


def statute_names() -> list[str]:
    return list(load_split("statutes").id)


def clean(text: str) -> str:
    """Light normalisation: drop the anonymisation tag, collapse whitespace."""
    text = text.replace("<ENTITY>", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def multihot(golds, n=N_LABELS) -> np.ndarray:
    y = np.zeros((len(golds), n), dtype=np.int8)
    for i, g in enumerate(golds):
        y[i, list(g)] = 1
    return y


def ranking_metrics(scores: np.ndarray, golds, ks=(1, 3, 5, 10, 20)) -> dict:
    """Hit@K (any gold in top K), Recall@K (share of gold found), Precision@K, MRR (first gold)."""
    order = np.argsort(-scores, axis=1)
    out = {}
    for k in ks:
        top = order[:, :k]
        found = np.array([len(set(top[i]) & g) for i, g in enumerate(golds)])
        sizes = np.array([len(g) for g in golds])
        out[f"Hit@{k}"] = float(np.mean(found > 0))
        out[f"Recall@{k}"] = float(np.mean(found / sizes))
        out[f"P@{k}"] = float(np.mean(found / k))
    ranks = []
    for i, g in enumerate(golds):
        pos = np.where(np.isin(order[i], list(g)))[0]
        ranks.append(1.0 / (pos[0] + 1))
    out["MRR"] = float(np.mean(ranks))
    return out
