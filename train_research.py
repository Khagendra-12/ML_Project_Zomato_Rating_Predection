"""Run the brand-disjoint Zomato experiment and export Streamlit artifacts."""
import argparse
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    PrecisionRecallDisplay, adjusted_rand_score, average_precision_score,
    brier_score_loss, davies_bouldin_score, mean_absolute_error, r2_score,
    roc_auc_score, root_mean_squared_error, silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline

from research_features import COORDINATES, ProfileFeatures, intervals, labels, predict_rating, profile_pipeline, stack_predict
from utils import normalize_brand, parse_cost, parse_rate

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/zomato.csv'
EXPORT = ROOT / 'outputs/rated_restaurants_segmented.csv'
GEOCODES = ROOT / 'data/bangalore_geocodes.csv'
OUT = ROOT / 'outputs/research'
BUNDLE = ROOT / 'models/research.joblib'
SEED = 42
COVERAGE = .90


def read_listings(demo=False):
    if demo:
        df = pd.read_csv(EXPORT, usecols=['name', 'cost', 'rating', 'cuisines', 'location'])
        df['address'] = ''
        df['rate'] = df['rating'].astype(str)
    else:
        if not RAW.exists():
            raise FileNotFoundError('Place the Kaggle CSV at data/zomato.csv, or run with --demo.')
        columns = ['name', 'address', 'rate', 'cuisines', 'location', 'rest_type', 'online_order',
                   'book_table', 'approx_cost(for two people)', 'listed_in(type)', 'reviews_list']
        df = pd.read_csv(RAW, usecols=columns).rename(columns={
            'approx_cost(for two people)': 'cost', 'listed_in(type)': 'listed_type'})
    return df


def clean_profiles(raw, demo=False):
    df = raw.copy()
    if not demo:
        df['rating'] = df['rate'].map(parse_rate).where(lambda values: values.between(1, 5))
        df['cost'] = df['cost'].map(parse_cost)

    df['cost'] = df['cost'].where(df['cost'].ge(0))
    for col in ('name', 'address', 'location', 'listed_type', 'rest_type', 'cuisines'):
        df[col] = df.get(col, pd.Series('', index=df.index)).fillna('').str.strip()
    for col in ('online_order', 'book_table'):
        value = df.get(col, pd.Series(np.nan, index=df.index, dtype=object))
        df[col] = value.astype('string').str.strip().str.casefold().map({'yes': 1., 'no': 0.})
    df['brand'] = df['name'].map(normalize_brand)
    if not demo:
        # Prefer a labeled listing when the same outlet occurs in several directory listings.
        df = df.assign(address_key=df['address'].str.casefold(), has_rating=df['rating'].notna())
        known_outlet = df['brand'].ne('') & df['address_key'].ne('')
        df = pd.concat([
            df[known_outlet].sort_values('has_rating', ascending=False, kind='stable')
            .drop_duplicates(['brand', 'address_key']),
            df[~known_outlet],
        ]).sort_index()
    df = df.reset_index(drop=True)
    missing = df['brand'].eq('')
    df.loc[missing, 'brand'] = '__unnamed_' + df.index[missing].astype(str)
    # Directory counts are label-free and available for a known brand at inference.
    df['brand_outlet_count'] = df.groupby('brand')['brand'].transform('size')
    for col in COORDINATES:
        df[col] = np.nan
    if GEOCODES.exists() and not demo:
        df = add_coordinates(df)
    return df


def load_profiles(demo=False):
    return clean_profiles(read_listings(demo), demo)


def add_coordinates(df):
    geocodes = pd.read_csv(GEOCODES, usecols=['address', 'lat', 'lon'])
    for col in ['lat', 'lon']:
        geocodes[col] = pd.to_numeric(geocodes[col], errors='coerce')
    geocodes = geocodes[geocodes['lat'].between(12.5, 13.5) & geocodes['lon'].between(77, 78.2)]
    geocodes['address_key'] = geocodes['address'].str.strip().str.casefold()
    geocodes = geocodes[geocodes['address_key'].fillna('').ne('')].drop_duplicates('address_key')
    lookup = geocodes.set_index('address_key')
    for col in ['lat', 'lon']:
        df[col] = df['address'].str.casefold().map(lookup[col])
    matched = df['lat'].notna() & df['lon'].notna()
    if matched.any():
        radians = np.radians(df.loc[matched, ['lat', 'lon']].to_numpy())
        counts = BallTree(radians, metric='haversine').query_radius(
            radians, r=1 / 6371.0088, count_only=True)
        df.loc[matched, 'restaurants_1km'] = counts - 1
    return df


def grouped_folds(X, repeats, count=4):
    groups = X['brand']
    for rep in range(repeats):
        yield from GroupKFold(n_splits=count, shuffle=True, random_state=SEED + rep).split(X, groups=groups)


def regression_scores(y, p):
    return {'RMSE': root_mean_squared_error(y, p), 'MAE': mean_absolute_error(y, p),
            'R²': r2_score(y, p)}


def classification_scores(y, p):
    return {'AP': average_precision_score(y, p), 'Brier': brier_score_loss(y, p),
            'ROC AUC': roc_auc_score(y, p)}


def search_regressors(X, y, folds, trials, jobs):
    constructors = {
        'Random forest': lambda p: RandomForestRegressor(
            n_estimators=65, random_state=SEED, n_jobs=jobs, **p),
        'LightGBM': lambda p: LGBMRegressor(
            n_estimators=140, random_state=SEED, n_jobs=jobs, verbosity=-1, **p),
        'CatBoost': lambda p: CatBoostRegressor(
            iterations=140, random_seed=SEED, thread_count=jobs, verbose=False,
            allow_writing_files=False, **p),
    }
    spaces = {
        'Random forest': lambda t: {'min_samples_leaf': t.suggest_int('min_samples_leaf', 2, 12),
                                    'max_features': t.suggest_float('max_features', .3, .85)},
        'LightGBM': lambda t: {'num_leaves': t.suggest_int('num_leaves', 12, 42),
                              'learning_rate': t.suggest_float('learning_rate', .035, .13)},
        'CatBoost': lambda t: {'depth': t.suggest_int('depth', 4, 7),
                              'learning_rate': t.suggest_float('learning_rate', .04, .15)},
    }
    candidates = {
        'Mean baseline': profile_pipeline(DummyRegressor()),
        'Ridge': profile_pipeline(Ridge(alpha=10)),
    }
    tuning = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for name, construct in constructors.items():
        print(f'Tuning {name}', flush=True)
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
        def score(trial):
            model = profile_pipeline(construct(spaces[name](trial)))
            errors = []
            for a, b in folds:
                fitted = clone(model).fit(X.iloc[a], y[a])
                errors.append(root_mean_squared_error(y[b], predict_rating(fitted, X.iloc[b])))
            return np.mean(errors)

        study.optimize(score, n_trials=trials)
        candidates[name] = profile_pipeline(construct(study.best_params))
        tuning.extend({'model': name, 'trial': t.number, 'RMSE': t.value,
                       'parameters': json.dumps(t.params)} for t in study.trials)
    pd.DataFrame(tuning).to_csv(OUT / 'optuna_trials.csv', index=False)
    return candidates


def fit_stack(candidates, X, y):
    # Every training prediction seen by the stack's Ridge excludes the row's brand.
    folds = list(grouped_folds(X, 1, count=3))
    out_of_fold = np.column_stack([
        cross_val_predict(est, X, y, cv=folds) for est in candidates
    ])
    return ([clone(est).fit(X, y) for est in candidates], Ridge(alpha=10).fit(out_of_fold, y))


def evaluate_cv(candidates, X, y, folds, task):
    rows = []
    score = regression_scores if task == 'Regression' else classification_scores
    for name, model in candidates.items():
        scores = []
        for a, b in folds:
            base, val = X.iloc[a], X.iloc[b]
            if isinstance(model, list):
                pred = stack_predict(fit_stack(model, base, y[a]), val)
            else:
                fitted = clone(model).fit(base, y[a])
                pred = (predict_rating(fitted, val) if task == 'Regression'
                        else fitted.predict_proba(val)[:, 1])
            scores.append(score(y[b], pred))
        for metric in scores[0]:
            values = [row[metric] for row in scores]
            rows.append({'Task': task, 'Model': name, 'Metric': metric,
                         'Mean': np.mean(values), 'SD': np.std(values, ddof=1), 'Folds': len(values)})
        print(f'CV complete for {name}', flush=True)
    return pd.DataFrame(rows)


def select(table, metric, maximize=False):
    rows = table[table['Metric'].eq(metric)]
    return rows.sort_values('Mean', ascending=not maximize).iloc[0]['Model']


def explain(fitted, train, stack=False):
    import shap
    background = train.sample(min(16, len(train)), random_state=SEED)
    examples = train.sample(min(16, len(train)), random_state=SEED + 1)
    # A fixed transformed feature space has identical semantics across all stack members.
    models = fitted[0] if stack else [fitted]
    transform = models[0][:-1]
    names = transform.named_steps['profile'].transform(background).columns
    bg, features = transform.transform(background), transform.transform(examples)
    if stack:
        ridge = fitted[1]
        def predict(matrix):
            return np.clip(ridge.predict(np.column_stack([
                model[-1].predict(matrix) for model in models])), 1, 5)
    else:
        def predict(matrix):
            return np.clip(models[0][-1].predict(matrix), 1, 5)
    explanation = shap.PermutationExplainer(predict, bg, feature_names=list(names), seed=SEED)(
        features, max_evals=2 * len(names) + 1, silent=True)
    importance = pd.Series(np.abs(explanation.values).mean(axis=0), index=names)
    importance.nlargest(30).rename('mean_abs_shap').to_csv(OUT / 'shap_importance.csv', index_label='feature')
    ax = importance.nlargest(15).sort_values().plot.barh(figsize=(8, 5))
    ax.set_xlabel('Mean absolute SHAP value (rating points)')
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / 'shap.png', dpi=135)
    plt.close(ax.figure)


def profile_segments(df):
    rng = np.random.default_rng(SEED)
    sample = df.sample(min(2200, len(df)), random_state=SEED)
    pipeline = profile_pipeline(KMeans(n_clusters=6, n_init=10, random_state=SEED), segment=True)
    pipeline.fit(sample)
    matrix = pipeline[:-1].transform(sample)
    labels_by_method = {}
    records = []
    for algorithm in ('KMeans', 'GMM', 'HDBSCAN'):
        runs = []
        for seed in range(3):
            subset = np.sort(rng.choice(len(sample), int(.85 * len(sample)), replace=False)) if seed else np.arange(len(sample))
            data = matrix[subset]
            estimators = {
                'KMeans': KMeans(n_clusters=6, n_init=10, random_state=SEED + seed),
                'GMM': GaussianMixture(n_components=6, covariance_type='diag', random_state=SEED + seed),
                'HDBSCAN': HDBSCAN(min_cluster_size=35, min_samples=10),
            }
            assigned = estimators[algorithm].fit_predict(data)
            keep = assigned >= 0
            clusters = len(np.unique(assigned[keep]))
            valid = 2 <= clusters < keep.sum()
            records.append({'Algorithm': algorithm, 'Run': seed, 'Clusters': clusters,
                            'Assigned fraction': keep.mean(),
                            'Silhouette': silhouette_score(data[keep], assigned[keep]) if valid else np.nan,
                            'Davies-Bouldin': davies_bouldin_score(data[keep], assigned[keep]) if valid else np.nan})
            runs.append(pd.Series(assigned, index=subset))
        labels_by_method[algorithm] = runs
    comparison = pd.DataFrame(records)
    for algorithm, runs in labels_by_method.items():
        reference = runs[0]
        for seed, run in enumerate(runs[1:], 1):
            mask = comparison['Algorithm'].eq(algorithm) & comparison['Run'].eq(seed)
            comparison.loc[mask, 'ARI vs full sample'] = adjusted_rand_score(reference.loc[run.index], run)
    comparison.to_csv(OUT / 'clustering.csv', index=False)
    segments = df[['name', 'location', 'cuisines', 'rest_type', 'cost']].copy()
    segments['Segment'] = pipeline.predict(df) + 1
    segments.to_csv(OUT / 'segments.csv', index=False)
    return pipeline


def review_experiment(train, test):
    """Compare all candidates on the same brands and reviewed outlets."""
    if 'reviews_list' not in train:
        return None

    def reviewed_rows(frame):
        cleaned = (frame['reviews_list'].fillna('')
                   .str.replace(r'(?i)\brated\s*[:=-]?\s*[0-5](?:\.\d+)?\b', ' ', regex=True)
                   .str.replace(r'(?i)\b[0-5](?:\.\d+)?\s*(?:/\s*5|out of 5|stars?)\b', ' ', regex=True)
                   .str.replace(r'(?i)\b[0-5]\s*[-–]\s*[0-5]\s*stars?\b', ' ', regex=True))
        keep = cleaned.str.contains(r'\b\w\w+\b', regex=True)
        return frame.loc[keep].assign(review_text=cleaned.loc[keep]).reset_index(drop=True)

    X, validation = reviewed_rows(train), reviewed_rows(test)
    if X['brand'].nunique() < 4 or len(validation) < 2:
        return None
    y = X['rating'].to_numpy()
    actual = validation['rating'].to_numpy()
    folds = list(grouped_folds(X, repeats=2))

    def text_features():
        return TfidfVectorizer(min_df=2, max_features=25_000, ngram_range=(1, 2), sublinear_tf=True)

    columns = ['brand', 'cost', 'cuisines', 'rest_type', 'listed_type', 'location',
               'online_order', 'book_table', 'brand_outlet_count', *COORDINATES]
    profile = make_pipeline(ProfileFeatures(), SimpleImputer(strategy='median', keep_empty_features=True))
    text = ColumnTransformer([('text', text_features(), 'review_text')])
    combined = ColumnTransformer(
        [('text', text_features(), 'review_text'), ('profile', profile, columns)], sparse_threshold=1.0)
    alphas = {'ridge__alpha': [1, 3, 10, 30, 100]}
    candidates = [
        ('Profile-only CatBoost', profile_pipeline(CatBoostRegressor(
            iterations=140, random_seed=SEED, thread_count=2, verbose=False, allow_writing_files=False)),
         {'model__depth': [4, 6, 7], 'model__learning_rate': [.05, .10]}),
        ('Review TF-IDF + Ridge', make_pipeline(text, Ridge(solver='lsqr')), alphas),
        ('Profile + review TF-IDF + Ridge', make_pipeline(combined, Ridge(solver='lsqr')), alphas),
    ]

    def score(model, features, target):
        return -root_mean_squared_error(target, predict_rating(model, features))

    searches = []
    for name, estimator, params in candidates:
        print(f'Tuning reviewed-outlet model: {name}', flush=True)
        search = GridSearchCV(estimator, params, cv=folds, scoring=score, error_score='raise')
        searches.append((name, search.fit(X, y)))

    results = []
    for name, search in searches:
        results.append({'Model': name, **regression_scores(actual, predict_rating(search, validation)),
                        'Train': len(X), 'Test': len(validation), 'CV RMSE': -search.best_score_,
                        'CV RMSE SD': search.cv_results_['std_test_score'][search.best_index_],
                        'Best parameters': json.dumps(search.best_params_, sort_keys=True)})
    baseline = [root_mean_squared_error(y[b], np.full(len(b), y[a].mean())) for a, b in folds]
    results.append({'Model': 'Mean baseline', **regression_scores(actual, np.full(len(actual), y.mean())),
                    'Train': len(X), 'Test': len(validation), 'CV RMSE': np.mean(baseline),
                    'CV RMSE SD': np.std(baseline), 'Best parameters': ''})
    frame = pd.DataFrame(results)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'review_experiment.csv', index=False)
    return frame


def write_results(cv, heldout, meta, reviews):
    lines = [
        '## Latest run', '',
        f"Source: **{meta['source']}**. Outlets: {meta['outlets']:,}. Rated outlets: {meta['rated']:,}.",
        f"Training, calibration and test rows: {meta['training']:,}, {meta['calibration']:,}, "
        f"{meta['test']:,}. Test positive prevalence: {meta['prevalence']:.1%}.",
        f"Coordinate coverage: {meta['coordinate_fraction']:.1%}. "
        f"Cold-start predictions: {meta['cold_start']:,}.", '',
        '| Task | Model | Metric | Repeated CV mean ± SD |',
        '|---|---|---|---:|',
    ]
    lines.extend(f"| {task} | {name} | {metric} | {mean:.4f} ± {sd:.4f} |"
                 for task, name, metric, mean, sd, _ in cv.itertuples(index=False, name=None))
    lines.extend(['', '| Held-out result | Value |', '|---|---:|'])
    lines.extend(f'| {key} | {value:.4f} |' for key, value in heldout.items())
    if reviews is not None:
        lines.extend(['', '| Post-opening comparison | Test R² | Test RMSE | Test MAE | CV RMSE | Train | Test |',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for row in reviews.to_dict('records'):
            lines.append(f"| {row['Model']} | {row['R²']:.4f} | {row['RMSE']:.4f} | "
                         f"{row['MAE']:.4f} | {row['CV RMSE']:.4f} | {row['Train']} | {row['Test']} |")
        lines.extend(['', 'All rows use the same reviewed outlets. Reviews are available after opening.'])
    readme = ROOT / 'README.md'
    start, end = '<!-- results:start -->', '<!-- results:end -->'
    if readme.exists():
        content = readme.read_text(encoding='utf-8')
        if start in content and end in content:
            head, rest = content.split(start, 1)
            _, tail = rest.split(end, 1)
            readme.write_text(head + start + '\n' + '\n'.join(lines) + '\n' + end + tail, encoding='utf-8')


def split_profiles(df):
    rated = df[df['rating'].notna()].copy()
    # Pick the fixed test fold before creating development CV or tuning models.
    dev_idx, test_idx = next(grouped_folds(rated, 1, count=5))
    dev, test = rated.iloc[dev_idx], rated.iloc[test_idx]
    train_idx, cal_idx = next(GroupShuffleSplit(n_splits=1, test_size=.23, random_state=SEED)
                              .split(dev, groups=dev['brand']))
    train, cal = dev.iloc[train_idx], dev.iloc[cal_idx]
    return train, cal, test


def fit_profile_models(train, trials=4, repeats=2, jobs=2):
    OUT.mkdir(parents=True, exist_ok=True)
    y = train['rating'].to_numpy()
    z = (y >= 4).astype(int)
    folds = list(grouped_folds(train, repeats))
    regressors = search_regressors(train, y, folds, trials, jobs)
    regressors['Stack'] = [regressors[name] for name in ('Ridge', 'LightGBM', 'CatBoost')]
    classifiers = {
        'Prevalence baseline': profile_pipeline(DummyClassifier(strategy='prior')),
        'Logistic regression': profile_pipeline(LogisticRegression(max_iter=800)),
        'Random forest classifier': profile_pipeline(RandomForestClassifier(
            n_estimators=100, min_samples_leaf=12, random_state=SEED, n_jobs=jobs)),
    }
    reg_cv = evaluate_cv(regressors, train, y, folds, 'Regression')
    clf_cv = evaluate_cv(classifiers, train, z, folds, 'Classification')
    cv = pd.concat([reg_cv, clf_cv], ignore_index=True)
    cv.to_csv(OUT / 'cv.csv', index=False)
    reg_name = select(reg_cv, 'RMSE')
    clf_name = select(clf_cv, 'AP', maximize=True)
    stack = reg_name == 'Stack'
    reg = fit_stack(regressors[reg_name], train, y) if stack else regressors[reg_name].fit(train, y)
    clf = classifiers[clf_name].fit(train, z)

    print(f'Selected {reg_name} and {clf_name}', flush=True)
    return {'regressor': reg, 'classifier': clf, 'reg_name': reg_name,
            'clf_name': clf_name, 'stack': stack, 'cv': cv}


def calibrate_models(models, cal):
    reg, clf = models['regressor'], models['classifier']
    stack = models['stack']
    rating = stack_predict if stack else predict_rating
    # Max residual per brand gives one exchangeable score per calibration group.
    residual = np.abs(cal['rating'].to_numpy() - rating(reg, cal))
    group_errors = pd.Series(residual).groupby(cal['brand'].to_numpy()).max().sort_values()
    rank = math.ceil((len(group_errors) + 1) * COVERAGE)
    radius = float(group_errors.iloc[rank - 1]) if rank <= len(group_errors) else 4.0

    cal_scores = clf.predict_proba(cal)[:, 1].reshape(-1, 1)
    calibrator = LogisticRegression().fit(cal_scores, cal['rating'].ge(4))

    return radius, calibrator


def evaluate_holdout(models, test, radius, calibrator):
    reg, clf = models['regressor'], models['classifier']
    clf_name = models['clf_name']
    rating = stack_predict if models['stack'] else predict_rating
    # Evaluate the frozen profile models on held-out brands.
    actual = test['rating'].to_numpy()
    is_high = actual >= 4
    pred = rating(reg, test)
    low, high = intervals(pred, radius)
    covered = (low <= actual) & (actual <= high)
    raw_prob = clf.predict_proba(test)[:, 1]
    prob = calibrator.predict_proba(raw_prob.reshape(-1, 1))[:, 1]
    heldout = regression_scores(actual, pred)
    heldout.update(classification_scores(is_high, prob))
    heldout.update({'Brier before calibration': brier_score_loss(is_high, raw_prob),
                    '90% interval outlet coverage': covered.mean(),
                    '90% interval brand coverage': pd.Series(covered).groupby(test['brand'].to_numpy()).all().mean(),
                    'Mean interval width': (high - low).mean(),
                    'Conformal radius': radius})
    pd.DataFrame(list(heldout.items()), columns=['Metric', 'Value']).to_csv(OUT / 'heldout.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    PrecisionRecallDisplay.from_predictions(is_high, prob, ax=axes[0], name=clf_name)
    axes[0].axhline(is_high.mean(), ls='--', color='gray', label='Prevalence')
    axes[0].legend()
    CalibrationDisplay.from_predictions(is_high, raw_prob, n_bins=8, strategy='quantile',
                                        name='Raw', ax=axes[1])
    CalibrationDisplay.from_predictions(is_high, prob, n_bins=8, strategy='quantile',
                                        name='Sigmoid calibrated', ax=axes[1])
    fig.tight_layout()
    fig.savefig(OUT / 'classification.png', dpi=135)
    plt.close(fig)

    return heldout


def export_run(df, train, cal, test, models, radius, calibrator, heldout,
               segments, reviews, demo=False):
    OUT.mkdir(parents=True, exist_ok=True)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    reg, clf = models['regressor'], models['classifier']
    reg_name, clf_name = models['reg_name'], models['clf_name']
    stack, cv = models['stack'], models['cv']
    rating = stack_predict if stack else predict_rating
    if reviews is None:
        (OUT / 'review_experiment.csv').unlink(missing_ok=True)
    cold = df[df['rating'].isna()]
    cold_result = cold[['name', 'address', 'location', 'rate']].copy()
    cold_pred = rating(reg, cold) if len(cold) else np.empty(0)
    cold_low, cold_high = intervals(cold_pred, radius)
    cold_result = cold_result.assign(predicted_rating=cold_pred, lower_90=cold_low, upper_90=cold_high)
    cold_result.to_csv(OUT / 'cold_start.csv', index=False)

    meta = {
        'source': 'Bundled rated export (demo, reduced fields)' if demo else 'Full Kaggle CSV',
        'outlets': len(df), 'rated': int(df['rating'].notna().sum()), 'training': len(train),
        'calibration': len(cal), 'test': len(test), 'prevalence': float(test['rating'].ge(4).mean()),
        'coordinate_fraction': float(df['lat'].notna().mean()), 'cold_start': len(cold),
        'regressor': reg_name, 'classifier': clf_name, 'radius': radius, 'stack': stack,
        'locations': sorted(df['location'].unique()), 'listed_types': sorted(df['listed_type'].unique()),
        'cuisines': sorted({part for value in df['cuisines'] for part in labels(value)}),
        'rest_types': sorted({part for value in df['rest_type'] for part in labels(value)}),
    }
    with NamedTemporaryFile(dir=BUNDLE.parent, suffix='.joblib', delete=False) as temporary:
        path = Path(temporary.name)
    try:
        joblib.dump({'meta': meta, 'regressor': reg, 'classifier': clf,
                     'calibrator': calibrator, 'segments': segments}, path, compress=3)
        os.replace(path, BUNDLE)
    finally:
        path.unlink(missing_ok=True)
    write_results(cv, heldout, meta, reviews)
    return meta


def run(demo=False, trials=4, repeats=2, jobs=2):
    df = load_profiles(demo)
    train, cal, test = split_profiles(df)
    models = fit_profile_models(train, trials, repeats, jobs)
    radius, calibrator = calibrate_models(models, cal)
    heldout = evaluate_holdout(models, test, radius, calibrator)
    reviews = review_experiment(train, test)
    explain(models['regressor'], train, models['stack'])
    segments = profile_segments(df)
    meta = export_run(df, train, cal, test, models, radius, calibrator,
                      heldout, segments, reviews, demo)
    print('Profile-only held-out results')
    print(pd.Series(heldout).to_string(), flush=True)
    if reviews is not None:
        print('Post-opening comparison on common reviewed outlets')
        print(reviews.drop(columns='Best parameters').to_string(index=False), flush=True)
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='Use the bundled rated export.')
    parser.add_argument('--trials', type=int, default=4, help='Optuna trials per tree model.')
    parser.add_argument('--repeats', type=int, default=2, help='Repeats of four-fold grouped CV.')
    parser.add_argument('--jobs', type=int, default=2, help='Tree model threads.')
    args = parser.parse_args()
    if min(args.trials, args.repeats, args.jobs) < 1:
        parser.error('trials, repeats and jobs must be positive')
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=args.jobs):
        run(**vars(args))
