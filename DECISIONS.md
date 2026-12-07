# Decision & findings log — Fraud Case

> Living file: every entry has a date, what was decided/observed and **why**. When changing course, mark the old entry `[revised]` instead of deleting it.
> Notebooks referenced below live in `notebooks/`; data in `data/`; saved model outputs in `artifacts/`.

## Scope (from the case brief)
- Deliverables: **a single notebook** · **.zip** with the classified Jan/2026 CSV + results **PDF** (+ optional extra material).
- Target: `flag_fraude` (exists only in the 2025 history; `transacoes_jan2026.csv` has no label → it is the blind test set).
- Business concerns: volume/scale, response time (immediate detection), **false positives** (legitimate customer wrongly blocked).

## Environment
- 2026-11-03 · venv in `.venv/` (pandas, sklearn, seaborn, networkx, jupyterlab…), kernel `atf-ds`, `requirements.txt` at the root.
- `01_eda.ipynb` = **exploration** notebook (draft). The single deliverable notebook will be consolidated later.
- 2026-11-03 · Working language switched to **English** (notebook, log, chat). Original column names/values stay as in the data; derived columns are in English (`hour`, `weekday`, `month`, `day`, `fraud`).

## Data facts (2026-11-03, `01_eda.ipynb`)
| # | Fact | Section |
|---|---|---|
| F1 | 523,525 rows, 0 nulls, 0 duplicates; ~1 transaction/minute throughout 2025 | 1 |
| F2 | Fraud = **3.91%** (20,485 cases; ratio ~1:25). In absolute terms these are not "few" examples | 2 |
| F3 | Monthly rate is stable (~3.7–4.0%) **except December: 5.4%**; the jump starts ~Dec 1st, concentrated in e-commerce and night | 2/2b |
| F4 | Derived columns are deterministic: `turno`=f(hour), `valor_categoria`=f(amount) (≤30 / ≤100 / >100), `cidade_regiao`=f(city), `tipo`=f(establishment name) → redundant among themselves | 1 |
| F5 | Highest univariate separation (AUC, level-rate encoding): `hour` .89 · `turno` .76 · `is_new_device` .70 · establishment .63. `score_interno` ≈ .50 (no apparent signal); `temperatura` ≈ .52. *(corrected: `hour` was .78 when treated as a raw number)* | 9 |
| F6 | `valor_transacao` has a **non-monotonic** relationship (rate rises up to ~R$30 and drops at the extremes; AUC .53 but KS .16) | 4 |
| F7 | Hour: fraud ~30% at 22–23h, ~7% at 12–14h, ~0% at 9–11h and 15–19h. Weekday is irrelevant | 5 |
| F8 | Strong, "rule-like" interactions: e.g. Food & Beverage×afternoon 17% while other types×afternoon 0%; new device×night 29% | 6 |
| F9 | Customers: 26,214 customers, ~20 transactions each, **~6.6 of 7 cities per customer** (not anchored to a place). Frauds-per-customer counts ≈ expected under independence; a customer's prior fraud does not raise the rate | 7 |
| F10 | `codigo_postal`: 521,905 unique values in 523,525 rows (0.3% repeat) → practically an ID; only 0.7% of test postal codes already exist in train | 7/8 |
| F11 | Test Jan/2026 (44,451 rows) has composition and distributions practically identical to train; 100% of customers already seen; no new categories | 8 |

## Decisions
- **D1 (2026-11-03) · Split** — 60/20/20 train/val/test, stratified by **month × class**, seed 42. *Why:* every split gets the same seasonal mix incl. December. *Trade-off:* a random split does not measure forward-in-time generalization → covered by D2. *Status: proposed by assistant, pending your confirmation.*
- **D2 (2026-11-03) · Seasonality stress test** — train on Jan–Nov, evaluate on December (`is_december` constant 0 in training). *Why:* Jan/2026 follows the December regime shift.
- **D3 (2026-11-03) · Models & selection** — `LR · signals` (6 flags), `LR · full` (hour one-hot, amount deciles, type, city, device, new device, December), `MLP` (sklearn). Tuned by **validation PR-AUC**; threshold = max F1 on validation; test touched once. No class weighting. `score_interno` and `temperatura_celsius` excluded (EDA: no/weak signal). *Primary metric:* PR-AUC (random ≈ 0.039).
- Notebook: `02_baseline_models.ipynb`.
- **D4 (2026-11-03) · Confirmed by the user:** cost scenarios **2:1 / 5:1 / 10:1** (missed fraud : false alarm) with FN cost = transaction amount and **5:1 as default**; **keep `is_december`** (model must work in all months; in January it is 0 = normal regime, assumes December is seasonal — untestable with one year); keep D1 split + December stress test; **no second model** (a cascade only if trees show a gap — they did not); the 3-zone table (two thresholds on one model) is an optional extra.
- **D5 (2026-11-03) · Model family (Block A):** by the pre-agreed tie rule (±0.01 val PR-AUC) the winner is **HistGradientBoosting**, statistically tied with the MLP. `03_tree_models.ipynb`.
- **D6 (2026-11-03) · Policy = three zones, edges set by certainty (user-accepted).** Red ≥ 0.73 = auto-block (0.73 is the validation cutoff where ≥ 80% of the flagged are fraud); Amber 0.33–0.73 = soft check (0.33 = the 2:1 break-even, 1/(1+2)); Green < 0.33 = approve. Edges are our *choices* (a precision rule and a cost assumption); the data supplies the cutoffs' exact values and the counts per zone. Strict / Balanced / Aggressive single-threshold menu stays as the comparison slide. Replaces the "5:1 default" idea of D4 as the headline policy.
- **D7 (2026-11-03) · Final notebook = short, narrative, mirrors the deck (user-directed).** Sections: summary box → fraud profile (signals, December atypical: holidays/bonus hypothesis, untestable) → how models were judged → experiments in the order **LR·full → LR·signals → MLP → trees → HistGB winner** → decisions. Decision story goes **simple → advanced**: (1) one cutoff at **1:1** (equal cost, 50%) → (2) change the costs, e.g. **2:1** (33%), plus 5:1/10:1 as the dial → (3) no single cutoff gives both → **three zones (recommended)**: red ≥ 0.73 block, amber 1/3–0.73 safety check (assumes a confirmation step exists), green < 1/3 approve. Grounding: idea is the user's hypothesis; handbook (ThresholdBased §Row-wise) supports a second verification layer. Future work: capacity-based edges; real cost ratios from the business. Notebooks 01–03 stay as supporting material. Use exact 1/3 (amber 45 tx/day, not 46).
- Single-cutoff menu (HistGB, test, per day, 56 frauds): 1:1 → 31 caught, 14 good blocked (1.0%) · 2:1 → 39, 24 (1.8%) · 5:1 → 53, 67 (4.9%) · 10:1 → 55, 85 (6.1%). Price per extra fraud caught: 1:1→2:1 ≈ 1.4 good customers, 2:1→5:1 ≈ 3.

## Model results (2026-11-03, `02_baseline_models.ipynb`)
| Model | val PR-AUC | **test PR-AUC** | test ROC-AUC | test precision / recall @ val-F1 threshold | test FP | Dec PR-AUC (trained Jan–Nov) |
|---|---|---|---|---|---|---|
| LR · signals | 0.210 | **0.207** | 0.836 | 0.29 / 0.41 | 4,186 | 0.263 |
| LR · full | 0.513 | **0.502** | 0.962 | 0.49 / 0.58 | 2,425 | 0.461 |
| MLP (16,) α=1e-2 | 0.682 | **0.686** | 0.985 | 0.62 / 0.68 | 1,729 | 0.593 |

- **M1** Val ≈ test for all models → no sign of overfitting to the validation set.
- **M2** Large gap LR → MLP (PR-AUC .50 → .69) while using the same features: strongly suggests the signal is in **interactions** (EDA F8), which a linear model without cross terms cannot express. Untested: LR + explicit interaction terms or a tree model would show if the NN is needed.
- **M3** In `LR · signals`, e-commerce has odds ratio **0.82** (<1): e-commerce is *not* a general fraud signal (3.1% vs 3.9% overall); it is elevated only in December (EDA 2b). Fuel (×2.3), new device (×6.9), night (×6.4) behave as expected.
- **M4** Trained on Jan–Nov, December PR-AUC drops for LR·full (.50→.46) and MLP (.68→.59). `LR · full` over-predicts in December (mean prob .090 vs actual .054), MLP is better calibrated (.051).
- **M5** Operating points: precision targets ≥0.5/0.7 are unreachable for `LR · signals`. MLP at 70% precision: recall ≈ 0.56 with ~1,080 false positives on test (vs. ~340 FP and recall 0.16 for LR·full). Very low thresholds are noisy (e.g. MLP at "precision 0.3" flags 13% of all transactions).
- **M6** Permutation importance (validation PR-AUC drop when a feature is shuffled): `hour` dominates both full models (LR .41, MLP .58 → 80–86% of their PR-AUC); then `new_device` (.19–.20). The biggest LR→MLP difference is `tipo_estabelecimento` (.056 → .294) and `cidade` (.018 → .124): the MLP uses type and city mostly **through interactions with hour/device**, consistent with M2. In `LR · signals`, `new_device` (.124) and `is_night` (.108) carry nearly everything; `is_ecommerce` ≈ 0 (see M3). `is_december` is almost irrelevant in all models (≤ .026).

- **M7** (`03`) Validation PR-AUC, best per family: HistGB **.688** · MLP .681 · RF .677 · Decision Tree .650 · LR·full .514. Bootstrap std of val PR-AUC ≈ .008, so HistGB/MLP/RF are a statistical tie; DT is ~.04 lower; LR far lower.
- **M8** Ceiling: four very different families plateau at ≈ .68–.69 PR-AUC and ROC-AUC ≈ .985; adding `score_interno` + `temperatura` changes nothing (−.0004). Reading [A]: remaining error is mostly irreducible noise given these features (labels look probabilistic per segment, not deterministic rules) → **stop tuning**.
- **M9** Test (once): PR-AUC HistGB .690 · MLP .685 · RF .674 · DT .648 · LR .502. At precision ≈ .7: recall .58 (HistGB, 1,134 FP) vs .16 for LR (334 FP). Scoring time per 1,000 tx: DT 0.07 ms, LR 1.5, MLP 1.6, RF 1.9, HistGB 5.0 — all fast enough.

- **M10** (HistGB, test, `artifacts/block_a_predictions.npz`) **Precision/FP vs recall:** at precision 0.8 → recall 0.26, 3.6 FP/day; at 0.9 → recall < 1%. Only 12% of true frauds get score ≥ 0.8 (median fraud score 0.58) → the model is rarely sure; high precision AND high recall is **not reachable with these features** (consistent with M8 ceiling).
- **M11** **Cost scenarios in daily terms** (threshold = 1/(1+ratio), ~1,434 tx/day, ~56 frauds/day): 1:1 → precision .69, recall .55, 14 FP/day · 2:1 → .61, .69, 24 FP/day · **5:1 → .44, .94, 67 FP/day (8.4% of all transactions flagged)** · 10:1 → .40, .99, 85 FP/day.
- **M12** **Calibration (Q4):** HistGB probabilities are well calibrated on test (bin means vs actual: .15→.16, .24→.24, .37→.36, .61→.56, .77→.79); slight over-confidence in 0.5–0.7. Cost thresholds can be used as is.
- **M13** (HistGB, test, recomputed 2026-11-03; per day ≈ 1,434 tx, 56 frauds) **Three zones at 0.33 / 0.73:** Red 17.8 tx (14.4 fraud, 3.5 legit, 80% fraud) · Amber 46.4 tx (24.6 fraud, 21.7 legit, 53% fraud) · Green 1,370 tx (17.1 fraud, 1,353 legit, 1.2% fraud). Red+Amber hold 69% of all frauds. Validation cutoffs by precision target: 0.8 → 0.729, 0.7 → 0.47, 0.5 → 0.221. Note: M11 was computed on the *test* predictions (cutoffs come from a formula, not tuned on test).

## Limitations / future work
- **Capacity-based edges:** instead of setting the amber edge by certainty or a cost ratio, set it by what the business can handle (e.g. "we can check ~45 transactions/day by SMS, so amber is the 45 transactions below red"). Replaces the cost assumption with a real-world limit; gives almost the same table here. Not done because no review capacity is known (user, 2026-11-03).
- No real confirmation/review step exists in the case, so the amber zone is an assumption.
- Random-split metrics are optimistic about the future; December is an unusual month, so the stress test is a worst-case check, not a forecast.
- Green still holds ~30% of all frauds (17/day): look-alike transactions the features cannot separate (ceiling, M8).

## Open questions
- ~~Default cost scenario (revisit D4)~~ → superseded by D6 (three zones; 2:1 only marks the green edge).
- **Threshold policy:** max-F1 is a placeholder. Which precision / FP budget is acceptable for the business case?
- **Is `is_december` usable?** In the Jan/2026 test set it is always 0. Do we want a calendar flag at all, or a rolling "recent fraud rate" feature that can adapt to regime changes?
- **Do we need the NN?** Try LR with interaction terms (e.g. hour × type, new device × hour) and/or gradient boosting to see whether the MLP gain is just interactions.
- **December (F3):** treat as a regime change? Affects the split (random × temporal) and the training window, since the test set (Jan/2026) comes right after the jump.
- **Hypothesis 2 (graphs / label propagation):** F9/F10 suggest customer and postal code do not form useful neighborhoods; what remains are edges by categorical attributes/hour (which a tabular model already captures). Revisit what the graph would add.
- **Metric:** with ~4% positives, define metric/threshold driven by the cost of false positives × missed fraud (PR-AUC, recall at a target precision).
- **Leakage/redundancy:** keep only `hour` or also `turno`? (F4)

## Final notebook status (2026-11-03)
- `fraud_case.ipynb` built and executed end to end (~1.5 min, no errors). Writes `transacoes_jan2026_classificado.csv` (44,451 rows; adds `fraud_probability`, `risk_zone`, `predicted_fraud` = 1 for red+amber, i.e. p ≥ 1/3) and `artifacts/final_numbers.json`.
- Jan sanity check: mean predicted probability 3.82% (2025 actual 3.91%); flagged 4.06% (expected 4.39%); zones/day red 19.3, amber 38.9, green 1,375.7 (expected 18.3 / 44.7 / 1,371.3). Looks like a normal month.
- December stress test (HistGB): 0.69 → 0.63 PR-AUC with December hidden (MLP .59, LR .46).
- Correction: "price per extra fraud caught" 1:1→2:1 is 1.4 good customers (earlier chat message said 1.2, rounded mentally); 2:1→5:1 is 3.0.
- Decision taken by the assistant, to confirm with the user: `predicted_fraud` = red + amber (≥ 1/3), `risk_zone` carries the action.
- **Deck (2026-11-03):** `fraud_case_presentation.pdf`, 10 slides, white + blue, built with matplotlib (`src/build_deck.py`). Slides: title · challenge · fraud profile · December · how models were judged · experiments · one cutoff (1:1/2:1/5:1) · three zones · January result · assumptions/next steps. Numbers recomputed from `artifacts/` and the classified CSV.
