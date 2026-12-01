# S6E11: picking by honest CV, own models to 0.9514, public members to 0.9526

DRAFT, not posted. Fill in the [PRIVATE] fields after 2026-11-30 and remove this line.

Private score 0.94927, rank [PRIVATE]. Both final files were chosen by nested 5-fold CV, never by the public board. Code, every run and every failure are in the repo: https://github.com/kabartay/playground-series-s6e11 (`docs/FINDINGS.md` is the long version of this post; `docs/DESIGN.md` logs all 38 rounds of decisions).

## Results

| File | CV (nested, 5-fold) | Public | Private |
| --- | --- | --- | --- |
| `stack_pub4wz` (final pick) | 0.95273 | 0.95325 | 0.94927 |
| `stack_pubwz` (final pick) | 0.95263 | 0.95293 | 0.94847 |
| `stack_pub5z` | 0.95254 | 0.95288 | 0.94861 |
| `stack_pub4` (own 21 + 152 public members, not picked) | 0.95225 | 0.95219 | 0.94931 |
| `stack_r12z` (own models only, no public files) | 0.95143 | 0.95164 | 0.94835 |
| Best single model, GLM-start LightGBM, 3 seeds | 0.95098 | not submitted | |

CV here is 5-fold stratified ROC-AUC on the 699,960 training rows (seed 42). Stack CVs are nested: the stacker is fitted on four folds of member OOF predictions and scored on the fifth.

## What the data is

The generator reuses values from the 20,000-row original dataset (CC0) and recombines them into new rows. No train or test row equals an original row on all 24 columns, but 85% to 100% of each continuous column's values occur in the original. So a row's exact value, its digits, its count and whether it repeats a pair of values from one original row all carry fraud signal that a plain tree cannot read from the raw number. Examples from the training rows:

- `velocity_score` and `merchant_risk_score` values that occur 20 to 100 times in train + test: fraud 10.3% (base 1.67%).
- Rows repeating the (`velocity_score`, `merchant_risk_score`) pair of one original row: 105,697 rows, fraud 0.81%.
- `amount_usd` values absent from the original: fraud 2.42% against 1.65%.

## The recipe

1. **Keys, encoded inside each fold.** Every column's exact value as a category, plus digit keys (integer part, tens, 0.1 resolution, first one and two significant digits, printed length, cents), GPT-2 token and 3-digit-chunk keys, joint keys for a few non-additive pairs (`merchant_category` x risk score is the strongest), and the count of every key. Target encodings use an m-estimate at three weights (5, 20, 100) side by side, cross-fitted inside the training fold.
2. **A logistic regression (GLM) first.** L2, C=0.01, on the logit encodings, one-hot columns and cubic splines.
3. **Shallow trees started from the GLM's logit.** 4-leaf LightGBM (`init_score`), XGBoost depth 2 (`base_margin`), CatBoost depth 4 (`baseline`). These are the strongest single models.
4. **A logistic stack** over member logits, C chosen by member count (0.01 to 1).

How CV moved along the way (single models):

| Step | CV |
| --- | --- |
| 31-leaf LightGBM, raw columns | 0.94690 |
| + in-fold target encoding of exact values, rounded keys, cents | 0.94854 |
| 4-leaf trees and pair keys | 0.94923 |
| Trees started from the GLM's logit | 0.95056 |
| All keys, artefact flags, three smoothing weights, joint keys, key counts | 0.95096 |

Shallow wins: 4 leaves beat 31 by +0.0006 to +0.0008 on all five folds, and 8 leaves lose 0.00006. Our reading is that the label is mostly a sum of per-column effects with a few interactions, which is why a GLM start plus small trees fits it well. We did not test that against a purpose-built additive model.

## Validation choices that mattered

- **One fold split for everything**, `StratifiedKFold(5, shuffle=True, random_state=42)`, so every OOF file can be stacked without leakage.
- **A change is adopted only if CV rises and at least 4 of 5 folds rise.** Most ideas failed this rule (list below).
- **Early stopping away from the scored fold.** Until round ten our boosters stopped on the fold they were then scored on. Choosing the round count on a 10% holdout of the training fold instead lowered single-booster CVs by 0.00004 to 0.00009 (lower on 4 or 5 of 5 folds each). The stacks moved by at most 0.00002.
- **Checking public OOF files before stacking them.** A file had to have the right row counts, a fold file equal to ours row by row (or a stated identical split), and an AUC within 0.0001 of the one its author reports. Several public members were left out for stopping on the validation fold or for test predictions from one fold's model only.
- **Adversarial validation**: a LightGBM cannot tell train rows from test rows (AUC 0.50013 on raw columns, 0.50071 with value counts). Reweighting train rows by p/(1-p) moves every model's OOF AUC by 0.00003 to 0.00008, in the same direction. That is the reason we trust CV over the public board, which scores about 60,000 rows with about a thousand frauds.

## Public members, the wide stack and the last steps

Own models stop near 0.9514. Adding checked public OOF members (GPT-2 target-first language models, compact LMs, RealMLP, TabM, TabPFN, GLMs, boosters) took the stack to 0.95225 at 173 members. goodpjw2008's nested stack of public members scores 0.95257 on our folds by itself. Our 21 own models plus that stack, stacked at C=0.01, is `stack_pub5` (0.95249).

Three small steps passed the 4-of-5 rule after that:

- **Zero-fraud zones with refitted edges** (published by daoviet, goodpjw2008 and Weni Mohamed). Because the zones were found on all training rows, we refitted each merchant-risk edge on the four training folds and applied it to the fifth. Sending zone rows to the bottom of the ranking adds +0.00005 on 5 of 5 folds.
- **A fit-free average**: 0.5 `stack_pub5` + 0.5 the wide stack on logit-ranks, then zones. CV 0.95263, +0.00009 over `stack_pub5z` on 4 of 5 folds. This is `stack_pubwz`.

- **A mean of four independently built nested stacks**: `stack_pub5`, goodpjw2008's wide stack, DavutKursun's 95-member stack and dhananjayk2609's 256-member stack (the last two from their notebook outputs), equal weights on logit-ranks, then zones. CV 0.95273, +0.00010 over `stack_pubwz` on 5 of 5 folds; public 0.95325. The four agree at rank correlation 0.996 to 0.998 out of fold but 0.991 to 0.999 on test, so averaging them cuts variance that any one stack carries. This is `stack_pub4wz`. Thanks to both authors for publishing their stacks' OOF scores.

## What did not help (CV against the 4-of-5 rule)

- Seed bags of trees and RealMLPs: stack -0.00002 (trees) and +0.00001 on 1 of 5 folds (RealMLPs).
- Deeper or slower boosters, CatBoost at depth 6, GLM C=0.003 or 0.03, more spline knots.
- Our own GPT-2 target-first language model (RunPod, after Chris Deotte's S6E10 write-up): CV 0.94396 after one epoch, 0.94717 after three. Its stack weight came from members carrying the same signal; `stack_pub5` fell to 0.95243.
- Two TPU-trained GPT-2 "Storyteller" members (mojjeed, DavutKursun) at 0.95003 and 0.95020 alone: `stack_pub5` 0.95240 to 0.95242. A strong new member of a family already in the pool adds nothing.
- XGBoost `rank:pairwise` instead of logloss on the GLM-start booster: per-fold AUC level with logloss (0.95066). A ranking margin has no common scale across folds, so its raw pooled OOF AUC falls to 0.94604 until you rank it within each fold. `stack_pub5` 0.95246, up on 1 of 5 folds.
- MinMax tail selection (let the most confident member decide the agreed tails): lower at every threshold tried.
- A residual booster started from the stack's logit: stops after 1 to 7 rounds.
- A FinTFM linear-readout member (my own small tabular foundation model): CV 0.94054, no stack gain.
- A fifth stack in the mean of four: a bagged stack (16 logistic stackers on random halves of 173 members) 0.95269, 0 of 5 folds up. Nested weights, G-mean, median, trimmed or least-correlated combinations of the stacks: 0.95268 to 0.95273, at most 3 of 5. The stacks correlate at 0.995 to 0.998, so how they are combined hardly matters.
- Ideas from older fraud competitions: undersampling bags (every fraud, 25% of legitimate rows per seed; Playground S3E4) 0.95033 against 0.95043; IEEE-CIS-style mean and SD per exact value, -0.0008 on 0 of 5 folds (the generator recombines values, so a value has no "client"); Isolation Forest and PCA reconstruction error, 0.811 alone without labels and nothing once 11,689 frauds are labelled.
- Test predictions from one refit on all rows instead of the mean of the fold models. CV cannot see this choice, so we simulated it one level down (each outer fold as the test set): the GLM lost 0.0001 on 4 of 5 folds, the GLM-start booster gained 0.0001 on 3 of 5, following its round count. Kept the fold mean.
- Pseudo-labelling: not run. A learning curve on the best booster (folds 0 and 1) still rises, by +0.0007 for the last 140k labelled rows. But with no train/test shift, pseudo-labels carry nothing the model that made them does not already know.
- Wider zero-fraud zones (zone 2 velocity limit 5.8, zone 3 edge 34.3, from a 2026-11-28 notebook): +0.00001 on 5 of 5 folds with the published edges, but those were read off all training rows. Searching the same two edges on the training folds alone puts one held-out fraud in the zone (fold 0, -0.0004); CV 0.95266. Kept the four zones as they were.

## Why more members stopped helping

![Rank correlation and MDS map of 256 members](https://raw.githubusercontent.com/kabartay/playground-series-s6e11/main/docs/figures/members.png)

The 256 members with OOF AUC of at least 0.945 (ours and public) have a median rank correlation of 0.976 and fall into 66 groups at correlation 0.99. Trees, GLMs, nets and language models overlap in one cloud.

![Fraud rate by score and where the remaining AUC is lost](https://raw.githubusercontent.com/kabartay/playground-series-s6e11/main/docs/figures/stack.png)

Each fraud costs AUC for every legitimate row scored above it. For the final stack, 75% of the remaining loss comes from the 25% of frauds scored between the 50th and 95th percentile, and under 1% from the 41% already in the top 1%. A new member helps only if it lifts those middle frauds, and members that agree at 0.976 rarely do. Both views need only out-of-fold vectors; the idea comes from aphoristicartist's "Geometry of what models learn" notebook.

## On the board

On our folds every CV-backed result meets at about 0.9526: the wide stack 0.95257, a 278-model pool (yashteotia) 0.95261, DavutKursun's 95-member stack 0.95257 and `stack_pubwz` 0.95263. DavutKursun's notebook calls it *The 0.9526 Wall*. Averaging four independent stacks got us 0.0001 past it, and nothing we found went further.

The public board sits higher. In the last week its top (0.957 and up) came from board models: blends of a few hundred scored submissions with weights fitted to their public scores, then pushed further along the same direction. They have no out-of-fold check. We did not probe the board, but we rebuilt the situation on labelled training rows: a random 60,000 rows (about 1,000 frauds) played the public part, the other 640,000 the private part, and 271 out-of-fold members played the scored files. A blend fitted on the "public" rows gained 0.0004 to 0.0036 there and lost 0.0005 to 0.0020 on the "private" rows, in all 20 random splits; pushing it 45% further, as the continuation notebooks did, roughly doubled the loss. Fitting on the labels is more than a few hundred scores reveal, so the sizes are an upper bound, but the sign never changed. The same honest file's AUC on a 60,000-row sample moved with an SD of 0.0029, wider than the whole public top. yashteotia's simulation found the same direction for selecting files by a public sample (+0.00027 there, -0.00010 on the rest). Both our picks are therefore the two best files by CV. [PRIVATE: one line on how the private board compared.]

## Notebooks

- *S6E11 | Own Models Only | Honest 5-Fold CV*: six own models, stack and zones, no public files (public 0.95155); version 4 adds the board simulation above.
- *FinTFM Starter: Playground Series S6E11*: the foundation-model readout, as a starting point rather than a competitive entry (public 0.94105).

## Thanks

Public OOF files and ideas from goodpjw2008, amanatar, busyaprime, dariushafshar, alexchilton, megayak, mathsonchain, Masaya Kawamata, yekenot, wenimohamed, mojjeed, DavutKursun and dhananjayk2609; notebooks and discussions read for ideas from Georgy Mamarin, Alex Chilton, evgendvorkin, aphoristicartist, daoviet, Weni Mohamed, asteriospanoras, yashteotia and Chris Deotte. Licences for each source are listed in `docs/FINDINGS.md` section 10. Our code is our own; the encoding and stacking methods are published prior art.
