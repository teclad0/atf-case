# Fraud Detection Case: Card Transactions

A financial institution reviews suspicious transactions mostly by hand. As volume grows, this gets slow. Some frauds are missed, and some good customers get blocked by mistake.

**Goal:** build a model that flags fraudulent transactions, use it to classify the transactions from January 2026, and present the results.

## Result in one paragraph

A gradient-boosted tree model (HistGradientBoosting) **catches about 7 in 10 frauds while blocking fewer than 2% of good customers**. One cutoff can't catch nearly every fraud without blocking a lot of good customers. So I recommend a **three-zone policy**:

| Zone | Rule | Action | Per day (2025 test set) |
|---|---|---|---|
| Red | probability ≥ 73% | block automatically | 18 transactions, ~8 in 10 are fraud. Only ~4 good customers blocked |
| Amber | 33% – 73% | safety check (SMS / app confirmation) | ~45 transactions, about half are fraud |
| Green | < 33% | approve | ~1,370 transactions, ~99% legitimate |

Red and amber together hold 69% of all frauds. Compared with a single cutoff, the zones cut the number of good customers blocked from 24 to about 4 a day. The other ~20 are asked to confirm instead.

## Data

| File | Rows | Description |
|---|---|---|
| `data/transacoes_historico_2025.csv` | 523,525 | 2025 transactions, labeled (`flag_fraude`). Fraud rate 3.9% |
| `data/transacoes_jan2026.csv` | 44,451 | January 2026, unlabeled (blind set) |
| `data/transacoes_jan2026_classificado.csv` | 44,451 | **Output:** January 2026 plus `fraud_probability`, `risk_zone`, `predicted_fraud` |

Column names are in Portuguese, as in the original data.

## How I solved it

1. **Exploration** ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)): fraud is concentrated, not random.
   - Hour of day is the strongest signal (~30% fraud at 22–23h, ~0% in most of the day).
   - New devices, mobile and fuel stations also stand out.
   - The internal score (`score_interno`) carries no signal.
   - December is unusual (5.4% vs 3.7–4.0% in other months), driven by e-commerce.
2. **Baselines** ([`notebooks/02_baseline_models.ipynb`](notebooks/02_baseline_models.ipynb)): logistic regression vs a small neural net, using the same features.
   - The neural net is much better (PR-AUC 0.50 → 0.69).
   - So the fraud pattern is about **combinations**, such as night + new device + fuel station.
3. **Tree models** ([`notebooks/03_tree_models.ipynb`](notebooks/03_tree_models.ipynb)): decision tree, random forest and HistGB.
   - Four very different model types all stop at about 0.69, so the limit comes from the features, not the model. I stopped tuning there.
   - HistGB wins by a small margin.
4. **Decision policy and January scoring** ([`notebooks/fraud_case.ipynb`](notebooks/fraud_case.ipynb), the **main notebook**). I built the policy from simple to advanced:
   - one cutoff with equal costs
   - then cost ratios (2:1, 5:1, 10:1)
   - then the three zones
   - Finally, I refit on all of 2025 and scored January.

### How models were judged
- **Split:** 60 / 20 / 20 train / validation / test, stratified by month and class. The test set was used **once**, at the end.
- **Main metric:** PR-AUC. It fits a problem with only 4% positives. Random guessing scores 0.04.
- **Stress test:** I trained on Jan–Nov and tested on the unseen December. HistGB drops 0.69 → 0.63 but the model ranking holds.
- **Sanity check on January:** the predicted fraud rate (3.8%) and the size of each zone match 2025. January looks like a normal month.

| Model | Test PR-AUC |
|---|---|
| Logistic regression, 6 hand-picked signals | 0.21 |
| Logistic regression, all columns | 0.50 |
| Decision tree | 0.65 |
| Random forest | 0.67 |
| Neural net (MLP, 16 units) | 0.69 |
| **HistGB (chosen)** | **0.69** |

All models score 1,000 transactions in under 10 ms, so they are fast enough for real-time use.

## Assumptions and next steps
- The amber zone assumes a safety check (SMS / app) exists and can handle ~45 checks a day. Without one, use the single-cutoff table in the main notebook.
- A missed fraud is assumed to cost about **2×** a false alarm. The business should confirm the real ratio. The notebook shows how the zones move if it changes.
- About 30% of frauds look like normal transactions with the current features. More data (customer history, device data, merchant history) is the next lever, not a bigger model.
- I had only one year of data, so I couldn't confirm whether the December pattern repeats every year.

## Repository structure

```
README.md                    this file
DECISIONS.md                 dated log of findings and decisions (what, and why)
notebooks/
  fraud_case.ipynb           main notebook: summary, models, policy, January scoring
  01_eda.ipynb               data exploration
  02_baseline_models.ipynb   logistic regression and neural net baselines
  03_tree_models.ipynb       tree models and model selection
src/build_deck.py            builds the presentation PDF from the saved results
reports/
  fraud_case_presentation.pdf  10-slide presentation of the case
  figures/                     extra figure (PR-AUC vs F1, explained)
artifacts/                   saved predictions and final numbers (used by the deck)
data/                        input data and the classified January file
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/          # run fraud_case.ipynb (~1.5 min)
python src/build_deck.py        # rebuilds reports/fraud_case_presentation.pdf
```

Notebooks `01`–`03` are the working notebooks behind the main one. `03_tree_models.ipynb` writes `artifacts/block_a_predictions.npz`, which the deck uses.

## Reference
Method choices (validation, metrics, thresholds) follow the *Reproducible Machine Learning for Credit Card Fraud Detection – Practical Handbook* (Le Borgne et al., ULB Machine Learning Group): <https://fraud-detection-handbook.github.io/fraud-detection-handbook/>.

**Stack:** Python, pandas, scikit-learn, matplotlib, seaborn, Jupyter.
