Private AUC 0.94927, rank [RANK] of 3,769. Both final files were chosen by nested 5-fold CV, never by the public board. The code, every run and every failure are in the repo: https://github.com/kabartay/playground-series-s6e11 (`docs/DESIGN.md` logs all 38 rounds of decisions; `docs/FINDINGS.md` is the long version of this post).

## Results

| File | CV (nested, 5-fold) | Public | Private |
| --- | --- | --- | --- |
| `stack_pub4wz` (final pick) | 0.95273 | 0.95325 | **0.94927** |
| `stack_pubwz` (final pick) | 0.95263 | 0.95293 | 0.94847 |
| `stack_pub5z` | 0.95254 | 0.95288 | 0.94861 |
| `stack_pub4` (own 21 + 152 public members, not picked) | 0.95225 | 0.95219 | 0.94931 |
| `stack_r12z` (own models only, no public files) | 0.95143 | 0.95164 | 0.94835 |
| Best single model, GLM-start LightGBM, 3 seeds | 0.95098 | not submitted | |

CV is 5-fold stratified ROC-AUC on the 699,960 training rows (seed 42). Stack CVs are nested: the stacker is fitted on four folds of member OOF predictions and scored on the fifth. Our best private file, `stack_pub4`, was 0.00004 above the pick.

## What the data is

The generator reuses values from the 20,000-row original dataset and recombines them into new rows. No train or test row equals an original row on all 24 columns, but 85% to 100% of each continuous column's values occur in the original. So a row's exact value, its digits, its count and whether it repeats a pair of values from one original row all carry fraud signal that a plain tree cannot read from the raw number:

- `velocity_score` and `merchant_risk_score` values that occur 20 to 100 times in train + test: fraud 10.3% (base 1.67%).
- Rows repeating the (`velocity_score`, `merchant_risk_score`) pair of one original row: 105,697 rows, fraud 0.81%.
- `amount_usd` values absent from the original: fraud 2.42% against 1.65%.

## The recipe

1. **Keys, encoded inside each fold.** Every column's exact value as a category, plus digit keys (integer part, tens, 0.1 resolution, first one and two significant digits, printed length, cents), GPT-2 token and 3-digit-chunk keys, joint keys for a few non-additive pairs (`merchant_category` x risk score is the strongest), and the count of every key. Target encodings use an m-estimate at three weights (5, 20, 100) side by side, cross-fitted inside the training fold.
2. **A logistic regression (GLM) first.** L2, C=0.01, on the logit encodings, one-hot columns and cubic splines.
3. **Shallow trees started from the GLM's logit.** 4-leaf LightGBM (`init_score`), XGBoost depth 2 (`base_margin`), CatBoost depth 4 (`baseline`). These are the strongest single models.
4. **A logistic stack** over member logits, C chosen by member count (0.01 to 1).

| Step (single models) | CV |
| --- | --- |
| 31-leaf LightGBM, raw columns | 0.94690 |
| + in-fold target encoding of exact values, rounded keys, cents | 0.94854 |
| 4-leaf trees and pair keys | 0.94923 |
| Trees started from the GLM's logit | 0.95056 |
| All keys, artefact flags, three smoothing weights, joint keys, key counts | 0.95096 |

Shallow wins: 4 leaves beat 31 by +0.0006 to +0.0008 on all five folds, and 8 leaves lose 0.00006. Our reading is that the label is mostly a sum of per-column effects with a few interactions, so a GLM start plus small trees fits it well.

## Validation choices that mattered

- **One fold split for everything**, `StratifiedKFold(5, shuffle=True, random_state=42)`, so every OOF file can be stacked without leakage.
- **A change is adopted only if CV rises and at least 4 of 5 folds rise.** Most ideas failed this rule.
- **Early stopping away from the scored fold.** Until round ten our boosters stopped on the fold they were then scored on. Choosing the round count on a 10% holdout of the training fold instead lowered single-booster CVs by 0.00004 to 0.00009.
- **Checking public OOF files before stacking them**: right row counts, a fold file equal to ours row by row, and an AUC within 0.0001 of the one its author reports. Several public members were left out for stopping on the validation fold or for test predictions from one fold's model only.
- **Adversarial validation**: a LightGBM cannot tell train rows from test rows (AUC 0.50013 on raw columns). That is why we trusted CV over the public board, which scored about 60,000 rows with about a thousand frauds.

## Public members and the four-stack mean

Own models stop near 0.9514. Adding checked public OOF members (GPT-2 target-first language models, compact LMs, RealMLP, TabM, TabPFN, GLMs, boosters) took the stack to 0.95225 at 173 members (`stack_pub4`). goodpjw2008's nested wide stack of public members scores 0.95257 on our folds by itself; our 21 own models plus that stack is `stack_pub5` (0.95249).

Three small steps passed the 4-of-5 rule after that:

- **Zero-fraud zones with refitted edges** (published by daoviet, goodpjw2008 and Weni Mohamed). The zones were found on all training rows, so we refitted each merchant-risk edge on the four training folds and applied it to the fifth. Sending zone rows to the bottom adds +0.00005 on 5 of 5 folds.
- **A fit-free average**, 0.5 `stack_pub5` + 0.5 the wide stack on logit-ranks, then zones: CV 0.95263 (`stack_pubwz`).
- **A mean of four independently built nested stacks**: `stack_pub5`, goodpjw2008's wide stack, DavutKursun's 95-member stack and dhananjayk2609's 256-member stack, equal weights on logit-ranks, then zones: CV 0.95273, up on 5 of 5 folds (`stack_pub4wz`). The four agree at rank correlation 0.996 to 0.998 out of fold but 0.991 to 0.999 on test, so averaging them cuts variance that any one stack carries. Thanks to both authors for publishing their stacks' OOF scores.

## What the private board said

![CV against private AUC of our scored stacks](https://raw.githubusercontent.com/kabartay/playground-series-s6e11/main/docs/figures/card.png)

- **Every file lost about 0.003 from public to private**: our own stacks 0.0030 to 0.0034, stacks with checked public members 0.0024 to 0.0029. The shift is shared by every file, so the order is what matters.
- **CV and the public board ranked our 16 stacks equally well** (rank correlation with private 0.83 each). Picking by CV lost nothing against picking by public score.
- **One component did not carry over.** The three stacks built on goodpjw2008's wide stack alone (`stack_pub5`, `stack_pub5z`, `stack_pubwz`) lost 0.0042 to 0.0045. Against `stack_pub4`, that stack added +0.00024 CV and +0.00065 public but -0.00071 private. CV cannot see how test predictions are made, so the cause is either in how its members' test predictions were made or in noise we cannot measure; the scores alone do not tell. Diluting it with two other stacks recovered most of the gap: `stack_pub4wz` scored 0.00080 above `stack_pubwz` on private.
- **What we would change**: let one of the two picks leave out the single largest public component. `stack_pub4` was such a file and scored best.

## What did not help (CV against the 4-of-5 rule)

- Seed bags of trees and RealMLPs; deeper or slower boosters; CatBoost at depth 6; other GLM C values or more spline knots.
- Our own GPT-2 target-first language model (RunPod, after Chris Deotte's S6E10 write-up): CV 0.94717 after three epochs; `stack_pub5` fell to 0.95243. Two TPU-trained GPT-2 members (mojjeed, DavutKursun, 0.95003 and 0.95020 alone) took it to 0.95240-0.95242. A strong new member of a family already in the pool adds nothing.
- XGBoost `rank:pairwise` instead of logloss: per-fold AUC level, stack up on 1 of 5 folds.
- A residual booster started from the stack's logit (stops after 1 to 7 rounds); MinMax tail selection; a fifth stack, nested weights, G-mean, median or trimmed means of the four stacks (0.95268 to 0.95273, at most 3 of 5).
- Older fraud-competition ideas: undersampling bags, IEEE-CIS-style mean and SD per exact value (the generator recombines values, so a value has no "client"), Isolation Forest and PCA reconstruction error.
- Pseudo-labelling: not run. With no train/test shift, pseudo-labels carry nothing the model that made them does not already know.
- **Wider zero-fraud zones.** Public notebooks widened the four zones to 7 and then 14 rectangles, each with zero frauds among all training rows. With the published edges they pass on 5 of 5 folds (+0.00001 to +0.00007), because zero held-out frauds is built in. Searching the same edges on the four training folds only lets 6 and 11 held-out frauds into the zones (CV 0.95246 and 0.95236, up on 2 and 0 of 5). An empty cell found by searching is empty partly by chance.

## Why more members stopped helping

![Rank correlation and MDS map of 256 members](https://raw.githubusercontent.com/kabartay/playground-series-s6e11/main/docs/figures/members.png)

The 256 members with OOF AUC of at least 0.945 (ours and public) have a median rank correlation of 0.976 and fall into 66 groups at correlation 0.99. Trees, GLMs, nets and language models overlap in one cloud.

![Fraud rate by score and where the remaining AUC is lost](https://raw.githubusercontent.com/kabartay/playground-series-s6e11/main/docs/figures/stack.png)

Each fraud costs AUC for every legitimate row scored above it. For the final stack, 75% of the remaining loss comes from the 25% of frauds scored between the 50th and 95th percentile, and under 1% from the 41% already in the top 1%. A new member helps only if it lifts those middle frauds, and members that agree at 0.976 rarely do. The idea for both views comes from aphoristicartist's "Geometry of what models learn" notebook.

## On the public board

On our folds every CV-backed result met at about 0.9526 (DavutKursun's *The 0.9526 Wall*); averaging four independent stacks got us 0.0001 past it. The public top (0.957 and up) came from board models: blends of scored submissions with weights fitted to their public scores, then pushed further in the same direction, with no out-of-fold check. We rebuilt that on labelled training rows, with 60,000 random rows as "public", the other 640,000 as "private" and 271 OOF members as the scored files. A blend fitted on the "public" rows gained 0.0004 to 0.0036 there and lost 0.0005 to 0.0020 on the "private" rows, in all 20 random splits. The same honest file's AUC on a 60,000-row sample moved with an SD of 0.0029, wider than the whole public top.

## Notebooks

- [S6E11 | Own Models Only | Honest 5-Fold CV](https://www.kaggle.com/code/muhakabartay/s6e11-own-models-only-honest-5-fold-cv): six own models, stack and zones, no public files (public 0.95155, private 0.94819).
- [FinTFM Starter: Playground Series S6E11](https://www.kaggle.com/code/muhakabartay/fintfm-starter-playground-series-s6e11): a small tabular foundation model's readout, as a starting point rather than a competitive entry.

## Thanks

Public OOF files and ideas from goodpjw2008, amanatar, busyaprime, dariushafshar, alexchilton, megayak, mathsonchain, Masaya Kawamata, yekenot, wenimohamed, mojjeed, DavutKursun and dhananjayk2609; notebooks and discussions read for ideas from Georgy Mamarin, Alex Chilton, evgendvorkin, aphoristicartist, daoviet, Weni Mohamed, mzishran, monya1, rishabhbafnaiiitd, asteriospanoras, yashteotia and Chris Deotte. Licences for each source are listed in `docs/FINDINGS.md`. Our code is our own; the encoding and stacking methods are published prior art.
