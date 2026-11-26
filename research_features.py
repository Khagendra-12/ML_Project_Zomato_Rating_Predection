"""Serializable feature transformations for the research training and app."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

CATEGORIES = ('cuisines', 'rest_type')
COORDINATES = ['lat', 'lon', 'restaurants_1km']


def labels(value):
    return [part.strip() for part in str(value).split(',') if part.strip()] if pd.notna(value) else []


class ProfileFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, segment=False, smoothing=20):
        self.segment = segment
        self.smoothing = smoothing

    def _location_mapping(self, locations, y):
        values = pd.DataFrame({'location': locations.to_numpy(), 'y': y})
        stats = values.groupby('location')['y'].agg(['sum', 'count'])
        prior = float(np.mean(y))
        return (stats['sum'] + self.smoothing * prior) / (stats['count'] + self.smoothing), prior

    def fit(self, X, y=None):
        self.encoders_ = {
            col: MultiLabelBinarizer().fit(X[col].map(labels)) for col in CATEGORIES
        }
        categoricals = ['location'] if self.segment else ['listed_type']
        self.categorical_ = categoricals
        self.onehot_ = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(X[categoricals])
        self.num_ = ['cost'] + [col for col in COORDINATES if X[col].notna().any()]
        if not self.segment:
            self.num_ += ['online_order', 'book_table', 'brand_outlet_count']
            self.locations_, self.prior_ = self._location_mapping(X['location'], np.asarray(y))
        return self

    def transform(self, X):
        numbers = X[self.num_].astype(float).copy()
        numbers['cost'] = np.log1p(numbers['cost'])
        if not self.segment:
            numbers['location_target_mean'] = X['location'].map(self.locations_).fillna(self.prior_)
        pieces = [numbers, pd.DataFrame(self.onehot_.transform(X[self.categorical_]),
                                         index=X.index, columns=self.onehot_.get_feature_names_out())]
        for col, encoder in self.encoders_.items():
            known = set(encoder.classes_)
            encoded = encoder.transform(X[col].map(lambda value: known.intersection(labels(value))))
            pieces.append(pd.DataFrame(encoded, index=X.index,
                                       columns=[f'{col}={part}' for part in encoder.classes_]))
        return pd.concat(pieces, axis=1).astype(np.float32)

    def fit_transform(self, X, y=None, **params):
        self.fit(X, y)
        result = self.transform(X)
        if self.segment:
            return result
        groups = X['brand'].to_numpy()
        count = min(4, len(np.unique(groups)))
        if count < 2:
            result['location_target_mean'] = 0.0
            return result
        y = np.asarray(y)
        for train, val in GroupKFold(n_splits=count).split(X, y, groups):
            mapping, prior = self._location_mapping(X['location'].iloc[train], y[train])
            result.iloc[val, result.columns.get_loc('location_target_mean')] = (
                X['location'].iloc[val].map(mapping).fillna(prior).to_numpy(dtype=np.float32)
            )
        return result


def segment_numeric_columns(frame):
    return [col for col in ('cost', *COORDINATES) if col in frame]


def profile_pipeline(model, *, segment=False):
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    preprocessing = imputer
    if segment:
        numeric = Pipeline([('imputer', imputer), ('scale', StandardScaler())])
        preprocessing = ColumnTransformer(
            [('numeric', numeric, segment_numeric_columns)], remainder='passthrough')
    return Pipeline([('profile', ProfileFeatures(segment=segment)),
                     ('imputer', preprocessing), ('model', model)])


def predict_rating(model, X):
    return np.clip(model.predict(X), 1, 5)


def intervals(predictions, radius):
    return np.maximum(1, predictions - radius), np.minimum(5, predictions + radius)


def stack_predict(stack, X):
    bases, ridge = stack
    matrix = np.column_stack([base.predict(X) for base in bases])
    return np.clip(ridge.predict(matrix), 1, 5)
