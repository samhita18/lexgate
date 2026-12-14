# LexGate: Legal Statute Identification with Guaranteed Abstention

LexGate reads the facts of an Indian criminal judgment and predicts which Indian Penal Code
sections apply. For each case it then decides whether the top prediction can be **auto-accepted**
or should go to a human reviewer. That decision comes with an error guarantee you can check on
held-out data.

Benchmark: **IL-TUR Legal Statute Identification (LSI)**. It has 100 IPC sections and is
multi-label, with 3.9 sections per case on average. There are 42,750 train, 10,181 dev and
13,019 test judgments. All numbers below are on the **full test set**.

## Results

| System | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| Frequency prior (ignores the case text) | 0.287 | 0.655 | 0.779 | 0.406 | 0.452 |
| v1: InLegalBERT + LoRA + DST re-ranking (200-case sample) | 0.195 | 0.635 | 0.770 | 0.394 | 0.371 |
| **v2: TF-IDF + per-section logistic regression** | **0.670** | **0.890** | **0.938** | **0.745** | **0.767** |

Other v2 numbers:
- Multi-label micro-F1 is 0.517 and macro-F1 is 0.356. Both use one threshold, chosen on dev.
- Per-section F1: Section 302 (murder) 0.79, Section 34 (common intention) 0.63.

**Reliability layer** (calibrated on dev, checked on test):

| Target error on accepted cases | Cases auto-accepted | Actual error on test |
|---|---|---|
| ≤ 10 % | 27.6 % | 8.8 % |
| ≤ 20 % | 67.6 % | 19.3 % |
| ≤ 30 % | 93.7 % | 30.0 % |

- Error without any abstention is 33.0 %. AURC (area under the risk-coverage curve) is 0.158.
- Calibration: isotonic regression cuts the top-1 expected calibration error from 0.056 to 0.018.
- Conformal statute sets: returning about 12.5 sections per case misses about 20 % of the gold
  sections, as promised (20.5 % on test). Returning about 23.6 sections misses 9.9 %.

![risk-coverage](results/risk_coverage.png)

## What changed from v1, and why

v1 was a research prototype. A check against a text-blind baseline showed that its final
pipeline ranked statutes **worse than always guessing the most common sections**. The causes:

| Problem in v1 | Fix in v2 |
|---|---|
| Trained on 6,000 of 42,750 cases | Trains on all 42,750 |
| Each judgment cut to 350 tokens (median length is about 530 words, 10 % exceed 2,800) | Reads the whole judgment |
| Evaluated on 200-500 case samples | Evaluated on all 13,019 test cases |
| DS discount = raw AUROC, so a useless signal (AUROC 0.5) still got half the weight | Discount = 2·(AUROC − 0.5): zero weight for no information |
| Best reachable belief was 0.4375 (two sources at 0.25), below the 0.50 Accept threshold, so Accept could never fire | Thresholds come from a statistical test, so Accept fires whenever a target is achievable |
| Thresholds tuned on the same sample they were reported on | Dev is split in two: one half fits, the other half calibrates, and test is only for reporting |

The v1 notebook is kept in `notebooks/archive/` with its outputs cleared and these issues noted.

## How it works

1. **Classifier** (`src/train_linear.py`). TF-IDF over word 1-2 grams (300k features) on the full
   judgment. One L2 logistic regression per section, with C = 4, set beforehand and not tuned.
2. **Evidence trace** (`src/evidence.py`). The model is additive, so each sentence's support for
   a section is its own TF-IDF vector times that section's weights. For every prediction it
   reports the strongest supporting sentence and the n-grams that drove it. The strength of that
   best sentence is also used as a reliability signal.
3. **Reliability** (`src/reliability.py`):
   - Calibration: temperature scaling vs isotonic regression.
   - Signals for "is the top-1 prediction right?": confidence, margin, entropy, sentence
     evidence and case length. They are combined by a small learned estimator.
   - **Accept/Abstain gate, Learn-then-Test.** It scans thresholds from strict to lenient and
     keeps the most lenient one whose Clopper-Pearson upper bound on the error is ≤ α. With
     probability ≥ 90 %, the error on accepted cases is then ≤ α.
   - **Conformal statute sets** (conformal risk control). They bound the expected share of gold
     sections that are missed.
   - **Dempster-Shafer fusion**, corrected, as a comparison.
4. **Evaluation** (`src/evaluate.py`). Ranking metrics, F1, per-section F1, and the
   risk-coverage figure.

`notebooks/lexgate_results.ipynb` walks through every result. It reads only `results/`, so it
opens without the dataset.

## Honest limitations

- **The reliability signals add little over plain confidence.** AUROC is 0.788 for the learned
  estimator, 0.783 for DST belief and 0.777 for confidence alone. The value of the reliability
  layer is the *guarantee*, not a better score.
- **A 5 % error target cannot be certified.** No confidence threshold gets there on dev, so the
  gate accepts nothing at α = 0.05.
- **It is a bag-of-words model.** It misses negation and legal reasoning. Rare sections are weak
  (macro-F1 0.36). A long-context transformer fine-tuned on all data is the natural next step.
- **The guarantees assume exchangeability.** Test cases must come from the same distribution as
  dev cases (same courts and period).
- **A little leakage remains.** IL-TUR masks statute mentions, but a few judgments still cite a
  section number, for example 50 of 13,019 test cases mention "section 302".

## Reproduce

```bash
pip install -r requirements.txt
# put the four IL-TUR lsi parquet files in data/ (see Data below)
./run_all.sh          # about 20 min on 2 CPU cores, no GPU needed
```

## Data

This repository contains **no data**. IL-TUR is gated on Hugging Face
(`Exploration-Lab/IL-TUR`, config `lsi`) and licensed **CC BY-NC-SA 4.0**. You need to request
access yourself and download `lsi/{train,dev,test,statutes}-00000-of-00001.parquet` into `data/`.
For the same reason, the published evidence examples list sentence positions only; the judgment
text is written only to the local, git-ignored `artifacts/` folder.

> Joshi et al., *IL-TUR: Benchmark for Indian Legal Text Understanding and Reasoning*, ACL 2024.

## Credits

Originally developed as a team project at VIT Chennai. The v2 rebuild, evaluation and reliability
layer are in this repository. Code is MIT licensed (see `LICENSE`); the dataset keeps its own
licence.
