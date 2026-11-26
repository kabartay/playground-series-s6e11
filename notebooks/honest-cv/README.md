# Own models, honest CV: public notebook draft

A teaching notebook: six of our own models (three GLMs, two shallow LightGBMs, one RealMLP) trained with
`src/train_gbdt.py` on the shared folds, a nested logistic stack, the zero-fraud zones checked with their
edges refitted inside each fold, a measurement of public-board noise, and a table of what did not help.

- `build_notebook.py` generates `s6e11-own-models-honest-cv.ipynb` and embeds `src/common.py`,
  `src/features.py` and `src/train_gbdt.py` as they are; edit the script or src/, not the notebook.
  Build: `uv run --no-project --with nbformat python notebooks/honest-cv/build_notebook.py`.
- Local check on cached runs (2026-11-19, the six members linked from runs/): stack 0.95129, with zones
  0.95135 (5 of 5 folds up), best single 0.95092.
- Kaggle version 2 (public, 2026-11-20) reproduced these exactly: stack 0.95129, with zones 0.95135
  (5 of 5 folds up), best single 0.95092. Version 1's submission scored 0.95155 public.
- Kaggle version 3 (2026-11-20): five rows added to "What did not help" (D29), and the embedded
  `train_gbdt.py` gains `--enc-seed` and GLM `solver` / `tol` with defaults that keep the old behaviour. The six
  members reproduced to five decimals; stack 0.95130, with zones 0.95136 (both +0.00001 against version 2).
- Kaggle: public since 2026-11-20 (owner's choice):
  https://www.kaggle.com/code/muhakabartay/s6e11-own-models-only-honest-5-fold-cv.
  `kaggle kernels push -p notebooks/honest-cv` publishes a new version (about 2.5 h on CPU).
- Kaggle version 4 (2026-11-26): the stacker and zones come from `src/stack.py` and `src/zones.py`, section 7
  adds the D35 simulation of public-board blending, section 9 five more negatives (D32-D34). Local check on
  cached runs: the same scores as version 2 (stack 0.95129, with zones 0.95135, 5 of 5 folds up).
  The Kaggle run (finished 23:20, about 2.6 h) printed the same: members 0.94949 to 0.95092, stack 0.95129,
  with zones 0.95135, 5 of 5 folds up; 16,730 of 299,984 test rows in a zone. Not submitted.
