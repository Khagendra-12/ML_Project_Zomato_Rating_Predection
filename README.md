# Zomato Restaurant Intelligence

This project estimates ratings from restaurant profiles, compares profile-based clustering methods, and evaluates a separate post-opening review-text model.

| File | What it is |
|---|---|
| `zomato_ml_project.ipynb` | The whole ML pipeline, by section: data collection → pre-processing and brand-disjoint split → regression → classification → final test → SHAP → clustering → Apriori rules → review text → cold start and export |
| `market_explorer.ipynb` | Market Explorer for new restaurant owners: best area finder, competition check, cuisine comparison, menu ideas |
| `app.py` | Streamlit app that loads the exported model bundle and the saved reports |

## Run on Windows PowerShell

Use Python 3.12 and run these commands from the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace zomato_ml_project.ipynb
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or open `zomato_ml_project.ipynb` and use **Restart Kernel and Run All**. Place the unzipped Kaggle Bengaluru CSV at `data/zomato.csv` before full training. Training regenerates `models/research.pkl`, writes reports to `outputs/research/`, and updates the results below. Without the CSV the notebook runs in presentation mode and shows the saved reports. Set `DEMO = True` in §0 to train on the bundled `outputs/rated_restaurants_segmented.csv`, which has fewer input fields. Raise `TRIALS` for a longer Optuna search, `REPEATS` for extra CV repeats, or lower `JOBS` to reduce CPU use. Train in the environment you use to launch the app. The model bundle is saved with cloudpickle, so the app needs no project modules.

### Market Explorer

`market_explorer.ipynb` and the app's **Market Explorer** tab rank localities by listed cuisine supply, check competitors by
cuisine and cost for two, compare two cuisines, and show cuisine pairings. They use the saved
`outputs/research/segments.csv` and work before model training if that report is present.
For dish-level ideas, add `data/zomato.csv`. The tools use the
`dish_liked` field from the Kaggle listing. A multi-cuisine outlet may list dishes from any of its cuisines.

These tools describe historical listing supply. They cannot estimate current demand or profitability.

### Add Bangalore geocodes

For full training, provide `data/bangalore_geocodes.csv` with headers `address,lat,lon`. Use geocoded addresses from the raw Bangalore CSV, with coordinates in decimal degrees. Match the full address, including any punctuation. Address matching ignores case and surrounding whitespace. Training computes the number of other matched outlets within 1 km using haversine distance. Missing coordinates are imputed within training folds when coordinates exist. Coordinate features are inactive if no valid matches are available.

## Evaluation

- The first seeded five-fold GroupKFold split sets aside test brands. The development set is split again by brand for training and calibration. Models and hyperparameters are selected by repeated four-fold GroupKFold on the training subset.
- Preprocessing lives in sklearn pipelines. Cuisine and restaurant-type indicators represent all labels observed in training. Smoothed target encoding for location uses out-of-group training encodings and maps unseen locations to the training target mean. Directory-level outlet count and density use label-free directory metadata.
- Ridge and mean baselines accompany Optuna-tuned random forest, CatBoost and LightGBM. A Ridge stack trains on group-disjoint out-of-fold predictions. Model selection uses RMSE and average precision (AP, a PR-AUC summary). The held-out results include AP, Brier, ROC AUC, precision–recall and reliability plots.
- Split conformal regression uses the largest calibration residual within each brand to target 90% simultaneous coverage for exchangeable brands. The report includes observed outlet and brand coverage and interval width. Prediction intervals are clipped to the rating scale.
- SHAP uses permutation approximation on a small training sample and a training background. Clustering compares KMeans, diagonal GMM and HDBSCAN on the same sample of up to 2,200 profiles. Stability is measured by adjusted Rand index on overlapping 85% subsamples with varying seeds. Silhouette and Davies–Bouldin exclude HDBSCAN noise. Use the assigned fraction alongside those metrics. KMeans provides six app segments and can directly assign new profiles.
- Cold-start export includes all deduplicated rows without a numeric rating. The review-text experiment strips explicit rating markers, compares profile-only CatBoost, text-only Ridge, and combined profile + text Ridge on identical reviewed outlets using brand-grouped CV and a held-out test.

<!-- results:start -->
## Latest run

Source: **Full Kaggle CSV**. Outlets: 12,494. Rated outlets: 9,504.
Training, calibration and test rows: 6,021, 1,719, 1,764. Test positive prevalence: 19.7%.
Coordinate coverage: 0.0%. Cold-start predictions: 2,990.

| Task | Model | Metric | Repeated CV mean ± SD |
|---|---|---|---:|
| Regression | Mean baseline | RMSE | 0.4323 ± 0.0080 |
| Regression | Mean baseline | MAE | 0.3492 ± 0.0066 |
| Regression | Mean baseline | R² | -0.0015 ± 0.0016 |
| Regression | Ridge | RMSE | 0.3831 ± 0.0113 |
| Regression | Ridge | MAE | 0.3021 ± 0.0094 |
| Regression | Ridge | R² | 0.2131 ± 0.0381 |
| Regression | Random forest | RMSE | 0.3798 ± 0.0116 |
| Regression | Random forest | MAE | 0.2989 ± 0.0080 |
| Regression | Random forest | R² | 0.2270 ± 0.0357 |
| Regression | LightGBM | RMSE | 0.3795 ± 0.0118 |
| Regression | LightGBM | MAE | 0.2981 ± 0.0086 |
| Regression | LightGBM | R² | 0.2278 ± 0.0405 |
| Regression | CatBoost | RMSE | 0.3758 ± 0.0099 |
| Regression | CatBoost | MAE | 0.2958 ± 0.0079 |
| Regression | CatBoost | R² | 0.2432 ± 0.0258 |
| Regression | Stack | RMSE | 0.3765 ± 0.0098 |
| Regression | Stack | MAE | 0.2965 ± 0.0080 |
| Regression | Stack | R² | 0.2404 ± 0.0292 |
| Classification | Prevalence baseline | AP | 0.2336 ± 0.0100 |
| Classification | Prevalence baseline | Brier | 0.1791 ± 0.0053 |
| Classification | Prevalence baseline | ROC AUC | 0.5000 ± 0.0000 |
| Classification | Logistic regression | AP | 0.5954 ± 0.0262 |
| Classification | Logistic regression | Brier | 0.1382 ± 0.0065 |
| Classification | Logistic regression | ROC AUC | 0.7706 ± 0.0168 |
| Classification | Random forest classifier | AP | 0.6050 ± 0.0239 |
| Classification | Random forest classifier | Brier | 0.1375 ± 0.0057 |
| Classification | Random forest classifier | ROC AUC | 0.7899 ± 0.0124 |

| Held-out result | Value |
|---|---:|
| RMSE | 0.3623 |
| MAE | 0.2829 |
| R² | 0.2664 |
| AP | 0.6410 |
| Brier | 0.1111 |
| ROC AUC | 0.8097 |
| Brier before calibration | 0.1163 |
| 90% interval outlet coverage | 0.9161 |
| 90% interval brand coverage | 0.9128 |
| Mean interval width | 1.1926 |
| Conformal radius | 0.5964 |

| Post-opening comparison | Test R² | Test RMSE | Test MAE | CV RMSE | Train | Test |
|---|---:|---:|---:|---:|---:|---:|
| Profile-only CatBoost | 0.2691 | 0.3641 | 0.2816 | 0.3820 | 5811 | 1689 |
| Review TF-IDF + Ridge | 0.4867 | 0.3051 | 0.2325 | 0.3153 | 5811 | 1689 |
| Profile + review TF-IDF + Ridge | 0.4928 | 0.3033 | 0.2310 | 0.3137 | 5811 | 1689 |
| Mean baseline | -0.0026 | 0.4264 | 0.3339 | 0.4348 | 5811 | 1689 |

All rows use the same reviewed outlets. Reviews are available after opening.
<!-- results:end -->

## Limitations

Normalized names approximate brands. Aliases can split a chain and generic names can merge independent restaurants. Food quality, service and other drivers of ratings are largely unobserved. The reported CV estimates were also used for tuning, so the held-out metrics are the final evaluation. Geocode density depends on coverage of the supplied directory. Review prose can still imply sentiment or mention scores in other forms. Unrated outlets have no observed outcomes for validating their predictions or interval coverage. Coverage for genuinely new outlets depends on how closely they resemble the calibration population.
