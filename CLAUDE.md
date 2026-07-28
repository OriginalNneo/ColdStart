# CLAUDE.md — 50.007 Machine Learning Course Project (GenAI Content Detection)

Read this before making changes. This project is intentionally kept simple in
structure (solo learning first, teammates joining later) — do not introduce
package/src abstractions unless explicitly asked to restructure for the team.

## 1. Project Summary

**Task:** binary text classification — human-authored (label 0) vs. machine-generated
(label 1).

- Course: 50.007 Machine Learning, SUTD
- Data: sampled subset of the GenAIDetect Workshop, COLING 2025 (Wang et al., 2025)
- Kaggle competition: `50-007-machine-learning-may-2026`
- **Evaluation metric: Macro-F1** (not accuracy) — always score/tune against this
- Working solo currently; will merge with a 5-person team later — keep code simple
  and readable so it's easy to hand off, not clever/abstracted.

## 2. Data (in `data/`, not committed)

| File | Rows | Columns | Notes |
|---|---|---|---|
| `train.csv` | 20,000 | `id, text, label` | Ground truth |
| `test.csv` | 6,999 | `id, text` | To predict |
| `train_features.csv` | 20,000 | `id, label, 0001..5000` | Precomputed TF-IDF-style features |
| `test_features.csv` | 6,999 | `id, 0001..5000` | Same feature space |
| `sample_submission.csv` | 6,999 | `id, label` | Submission format |

**Verified facts:**
- Class balance: 62.5% label 1 (AI), 37.5% label 0 (human) — moderately imbalanced,
  matters for Macro-F1.
- Text length: 27–17,436 chars, median ≈ 1,146.
- The 5,000 given features are L2-normalized, ~98.6% sparse TF-IDF-style vectors.
- `test.csv` mixes ~5,000 numeric IDs (likely public leaderboard) and ~1,999
  UUID-style IDs (likely private leaderboard, matching train's ID format — this is
  the split the bonus marks are based on). Don't over-tune to the live public score;
  always validate against your own held-out split first.

## 3. Required Tasks (baseline — must be done regardless of extensions)

| Task | Deliverable | Constraint |
|---|---|---|
| 1 | Logistic regression **from scratch** | No sklearn/statsmodels LogisticRegression in the submitted model. sklearn's version may be used only as a side-by-side sanity check. |
| 2 | PCA + KNN | sklearn allowed. Components ∈ {2000, 1000, 500, 100}; `KNeighborsClassifier(n_neighbors=2)` fixed. |
| 3 | Best model on Kaggle leaderboard | No deep learning / LLMs — classical ML only. Scored on Macro-F1. |
| 4 | Report | How the best model works, tuning roadmap, difficulties faced, anything self-learned beyond the syllabus. |

Rules: never manually label the test set (will be detected). Don't chase 100%
Macro-F1 — that's an overfitting signal, not a goal.

## 4. Stretch Goals (going beyond the minimum — this is the actual point of doing
   this solo first)

Pick from these; not all are required, but they're the intended depth for this
phase of the project. Prioritized roughly by effort → depth payoff:

**Tier 1 — deepen Task 1's math**
- Numerical gradient checking: compare the analytical gradient to
  `(J(w+eps) - J(w-eps)) / (2*eps)` before trusting the from-scratch implementation.
- Implement momentum and Adam optimizers from scratch (in addition to vanilla GD) and
  compare convergence speed/stability on the same loss surface.
- Regularization path: train across a range of L2 `lambda`, plot how weight
  magnitudes shrink — doubles as a feature-importance view.

**Tier 2 — depth on Task 2 + rigorous model comparison**
- Implement PCA from scratch (eigendecomposition of the covariance matrix or power
  iteration) and cross-check against `sklearn.decomposition.PCA` output.
- Learning curves (Macro-F1 vs. training set size) and validation curves (Macro-F1
  vs. a hyperparameter like `lambda` or tree depth) to diagnose bias/variance.
- McNemar's test between the top 2 candidate models before declaring one "better" —
  a raw Macro-F1 gap on ~2,000 validation rows may not be statistically significant.

**Tier 3 — ambitious, ties into real GenAI-detection research concerns**
- Interpretability: permutation importance or SHAP on the best Task 3 model — check
  whether it's keying on genuine stylistic signal vs. a domain-shortcut (the corpus
  mixes different text domains, e.g. scientific abstracts and peer-review text).
- Calibration check: reliability diagram + Brier score, not just Macro-F1.
- Robustness probe: lightly perturb some test texts (synonym swaps, punctuation
  changes) and check whether predictions flip.

Log every stretch-goal experiment in `notes.md` alongside the required-task results
— these become strong Task 4 report material ("self-learned beyond the syllabus").

## 5. Repo Layout (kept intentionally flat)

```
1D Project/
├── CLAUDE.md
├── requirements.txt
├── .gitignore
├── data/                              <- raw Kaggle CSVs (gitignored)
├── utils.py                           <- shared seed, CV split, macro_f1, threshold tuning
├── notes.md                           <- your running math derivations + experiment log
├── 01_logreg_from_scratch.ipynb       <- Task 1 + Tier 1 stretch goals
├── 02_pca_knn.ipynb                   <- Task 2 + Tier 2 stretch goals
├── 03_leaderboard_model.ipynb         <- Task 3 (feature engineering, models, ensembling)
└── 04_advanced_extensions.ipynb       <- Tier 3 stretch goals (interpretability, calibration, robustness)
```

No `src/` package, no notebook-to-notebook imports beyond `utils.py`. When the team
regroups, refactor only the pieces that must be consistent across 5 people (seed,
CV split, scoring function) — not before.

## 6. Shared Conventions

- `RANDOM_STATE = 42` and a single `get_cv_splitter()` (Stratified 5-fold) in
  `utils.py` — reuse everywhere so results are comparable across notebooks and,
  later, teammates.
- Always score with `f1_macro` (never accuracy or default binary F1) in any
  `cross_val_score`, `GridSearchCV`, or manual evaluation.
- Fit any transformer (PCA, scaler, vectorizer, selector) on train only, then
  `.transform()` on validation/test — never fit on test data.
- Log every experiment (required task or stretch goal) in `notes.md` with the
  Macro-F1 achieved and a one-line takeaway.
- Prediction file format: `id,label` columns, matching `data/sample_submission.csv`.

## 7. Math Reference

- Logistic regression: `p = sigmoid(w^T x + b)`, binary cross-entropy + L2 term
  `(lambda/2n)||w||^2`, gradients `dJ/dw = (1/n) X^T(p-y) + (lambda/n) w`,
  `dJ/db = (1/n) sum(p-y)`.
- PCA: eigendecomposition of `C = (1/(n-1)) X^T X`; reduced representation
  `X @ V_k`; explained variance ratio = cumulative eigenvalues / total.
- KNN: majority vote among `k` nearest neighbours (k=2 fixed for Task 2 — expect
  instability, worth discussing).
- Macro-F1: `(F1_class0 + F1_class1) / 2`.

## 8. When Working in This Repo (instructions for Claude Code)

- Keep everything in notebooks + `utils.py` — do not propose a `src/` package
  restructure unless explicitly asked (that's a later, team-phase decision).
- Never introduce deep learning (torch, tensorflow, transformers) for Task 3 or any
  stretch goal — violates the project's classical-ML-only constraint.
- Task 1's logistic regression must have zero dependency on
  `sklearn.linear_model.LogisticRegression` in the final implementation.
- When implementing a Tier 1/2/3 stretch goal, first check `notes.md` for whether
  it's already been attempted, and append a new entry after finishing.
- Ask before installing any new package not already in `requirements.txt`.
