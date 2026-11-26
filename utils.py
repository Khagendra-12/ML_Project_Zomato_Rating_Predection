import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAW_CSV = "data/zomato.csv"

USE_COLS = [
    "url", "name", "address", "online_order", "book_table", "rate", "votes",
    "location", "rest_type", "dish_liked", "cuisines",
    "approx_cost(for two people)", "listed_in(type)", "listed_in(city)",
]

NUMERIC_CORE = ["log_cost", "n_cuisines"]


def parse_rate(x):
    if pd.isna(x):
        return np.nan
    m = re.match(r"^\s*(\d(?:\.\d)?)\s*/\s*5", str(x))
    return float(m.group(1)) if m else np.nan


def parse_cost(x):
    if pd.isna(x):
        return np.nan
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return np.nan

def normalize_brand(name):
    if pd.isna(name):
        return ""

    name = str(name).casefold().strip()
    name = re.sub(r"[^\w\s]", "", name)
    name = re.sub(r"\s+", " ", name)

    return name.strip()

def clean_zomato(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df = df.rename(columns={"approx_cost(for two people)": "cost",
                            "listed_in(type)": "listed_type",
                            "listed_in(city)": "listed_city"})
    df["rating"] = df["rate"].apply(parse_rate)
    df["cost"] = df["cost"].apply(parse_cost)
    df["online_order"] = (df["online_order"].str.strip().str.lower() == "yes").astype(int)
    df["book_table"] = (df["book_table"].str.strip().str.lower() == "yes").astype(int)

    df = (df.sort_values("votes", ascending=False)
            .drop_duplicates(subset=["name", "address"], keep="first")
            .reset_index(drop=True))

    df["location"] = df["location"].fillna("Unknown").str.strip()
    df["rest_type"] = df["rest_type"].fillna("Unknown").str.strip()
    df["cuisines"] = df["cuisines"].fillna("").str.strip()
    df.loc[df["cost"] < 0, "cost"] = np.nan
    df["log_cost"] = np.log1p(df["cost"])
    df["log_votes"] = np.log1p(df["votes"])
    df["cuisine_list"] = df["cuisines"].apply(split_cuisines)
    df["n_cuisines"] = df["cuisine_list"].apply(len)
    df["main_rest_type"] = df["rest_type"].str.split(",").str[0].str.strip()

    df["brand"] = df["name"].apply(normalize_brand)
    missing = df["brand"].eq("")
    df.loc[missing, "brand"] = ("__unknown_" + df.index[missing].astype(str))

    return df


def split_cuisines(s):
    return [c.strip() for c in str(s).split(",") if c.strip()]


def make_schema(df, n_loc=20, n_cuisine=15, n_rt=10):
    top_loc = df["location"].value_counts().head(n_loc).index.tolist()
    top_rt = df["main_rest_type"].value_counts().head(n_rt).index.tolist()
    all_c = pd.Series([c for lst in df["cuisine_list"] for c in lst])
    top_c = all_c.value_counts().head(n_cuisine).index.tolist()
    return {"locations": top_loc, "rest_types": top_rt, "cuisines": top_c}


def build_features(df, schema, include_votes=self.include_votes):
    X = pd.DataFrame(index=df.index)
    X["log_cost"] = df["log_cost"].values if "log_cost" in df else np.log1p(df["cost"].values)
    X["n_cuisines"] = df["cuisine_list"].apply(len).values
    X["online_order"] = df["online_order"].values
    X["book_table"] = df["book_table"].values
    for loc in schema["locations"]:
        X[f"loc_{loc}"] = (df["location"] == loc).astype(int).values
    for rt in schema["rest_types"]:
        X[f"rt_{rt}"] = (df["main_rest_type"] == rt).astype(int).values
    for c in schema["cuisines"]:
        X[f"cuisine_{c}"] = df["cuisine_list"].apply(lambda l, c=c: int(c in l)).values
    if include_votes:
        X["log_votes"] = np.log1p(df["votes"].values)
    return X

class RestaurantFeatureTransformer(
    BaseEstimator,
    TransformerMixin
):
    def __init__(self, n_loc=20, n_cuisine=15, n_rt=10, include_votes=False):
        self.n_loc = n_loc
        self.n_cuisine = n_cuisine
        self.n_rt = n_rt
        self.include_votes = include_votes

    def fit(self, X, y=None):
        self.schema_ = make_schema(
            X,
            n_loc=self.n_loc,
            n_cuisine=self.n_cuisine,
            n_rt=self.n_rt
        )

        return self

    def transform(self, X):
        return build_features(
            X,
            self.schema_,
            include_votes=False
        )
def make_ml_pipeline(model, scale=False):

    steps = [
        ("features", RestaurantFeatureTransformer()),
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    steps.append(("model", model))

    return Pipeline(steps)

def make_user_row(cost, cuisines, location, rest_type, online_order, book_table, votes=0):
    return pd.DataFrame([{
        "cost": float(cost),
        "log_cost": np.log1p(float(cost)),
        "cuisine_list": list(cuisines),
        "location": location,
        "main_rest_type": rest_type,
        "online_order": int(online_order),
        "book_table": int(book_table),
        "votes": votes,
    }])


def classification_metrics(y_true, y_pred, y_score=None, y_prob=None):

    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix, roc_auc_score,
        average_precision_score, brier_score_loss
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall (Sensitivity)": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y_true, y_pred, zero_division=0)
    }

    if y_score is not None:
        out["ROC-AUC"] = roc_auc_score(y_true, y_score)
        out["AP"] = average_precision_score(y_true, y_score)

    if y_prob is not None:
        out["Brier Score"] = brier_score_loss(y_true, y_prob)

    return out


def regression_metrics(y_true, y_pred):
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Correlation": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }
