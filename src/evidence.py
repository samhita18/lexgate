"""Evidence trace: which sentences of the judgment support each predicted IPC section.

The linear model is additive over TF-IDF features, so a sentence's support for section j is
its own TF-IDF vector dotted with that section's weights. For every case we keep, per section,
the strongest supporting sentence. This gives:
  * a human-readable trace (top sentences + the n-grams that drove them), and
  * a reliability signal: how strongly the single best sentence supports the top-1 section
    (a prediction resting on one clearly relevant sentence is more trustworthy than one
    assembled from many weak cues).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, RES, clean, load_split, statute_names  # noqa: E402

CHUNK = 50_000


def sentence_support(vec, W, texts):
    """Return (n_cases, 100) best-sentence score and (n_cases, 100) index of that sentence."""
    sents, owner = [], []
    for i, t in enumerate(texts):
        sents.extend(t)
        owner.extend([i] * len(t))
    owner = np.array(owner)
    n_cases, L = len(texts), W.shape[1]
    best = np.full((n_cases, L), -np.inf, dtype=np.float32)
    arg = np.zeros((n_cases, L), dtype=np.int32)
    starts = np.r_[0, np.cumsum([len(t) for t in texts])[:-1]]
    for c0 in range(0, len(sents), CHUNK):
        Xs = vec.transform(sents[c0:c0 + CHUNK])
        S = np.asarray(Xs @ W, dtype=np.float32)
        own = owner[c0:c0 + CHUNK]
        for r in range(len(S)):          # running max per case (rows are grouped by case)
            i = own[r]
            better = S[r] > best[i]
            best[i, better] = S[r, better]
            arg[i, better] = c0 + r - starts[i]
        print(f"  {min(c0 + CHUNK, len(sents))}/{len(sents)} sentences", flush=True)
    best[np.isinf(best)] = 0.0
    return best, arg


def top_terms(vec, W, sentence, j, k=6):
    x = vec.transform([sentence])
    idx = x.indices
    contrib = x.data * W[idx, j]
    order = np.argsort(-contrib)[:k]
    names = vec.get_feature_names_out()
    return [names[idx[o]] for o in order if contrib[o] > 0]


def main():
    with open(ART / "linear_model.pkl", "rb") as f:
        m = pickle.load(f)
    vec, W = m["vectorizer"], m["W"]
    names = statute_names()
    for split in ("dev", "test"):
        df = load_split(split)
        print(split, flush=True)
        best, arg = sentence_support(vec, W, list(df.text))
        logits = np.load(ART / f"linear_logits_{split}.npy")
        top1 = logits.argmax(1)
        np.save(ART / f"linear_evidence_{split}.npy", best[np.arange(len(df)), top1])
        np.save(ART / f"linear_sentbest_{split}.npy", best)
        np.save(ART / f"linear_sentarg_{split}.npy", arg)

        if split == "test":              # write a few readable traces
            rng = np.random.default_rng(1)
            traces = []
            for i in rng.choice(len(df), 8, replace=False):
                top = np.argsort(-logits[i])[:3]
                item = {"case_id": df.id[i], "gold": sorted(names[g] for g in df.gold[i]), "predictions": []}
                for j in top:
                    s = df.text[i][arg[i, j]]
                    item["predictions"].append({
                        "section": names[j], "probability": float(1 / (1 + np.exp(-logits[i, j]))),
                        "correct": bool(j in df.gold[i]), "best_sentence_index": int(arg[i, j]),
                        "best_sentence": s[:400], "driving_terms": top_terms(vec, W, s, j)})
                traces.append(item)
            # Full trace with judgment text stays local (artifacts/ is git-ignored): the dataset
            # licence does not allow redistributing it. The published copy drops the text.
            (ART / "evidence_examples_with_text.json").write_text(json.dumps(traces, indent=2, ensure_ascii=False))
            for t in traces:
                t.pop("case_id")
                for p in t["predictions"]:
                    p.pop("best_sentence")
            (RES / "evidence_examples.json").write_text(json.dumps(traces, indent=2))


if __name__ == "__main__":
    main()
