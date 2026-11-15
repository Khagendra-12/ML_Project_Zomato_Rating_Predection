"""
Shared helpers for the Zomato Restaurant Intelligence project.

Both the notebook and the Streamlit app import from here, so the app builds
features EXACTLY the same way the models were trained.
"""
import re
import numpy as np
import pandas as pd

RAW_CSV = "data/zomato.csv"

# Columns we actually need (skips the huge reviews_list / menu_item text columns
# so loading takes seconds instead of minutes).
USE_COLS = [
    "url", "name", "address", "online_order", "book_table", "rate", "votes",
    "location", "rest_type", "dish_liked", "cuisines",
    "approx_cost(for two people)", "listed_in(type)", "listed_in(city)",
]

NUMERIC_CORE = ["log_cost", "n_cuisines"]  # continuous columns (used for polynomial features)


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def parse_rate(x):
    """'3.8/5' or '3.8 /5' -> 3.8 ; 'NEW', '-', NaN -> NaN."""
    if pd.isna(x):
        return np.nan
    m = re.match(r"^\s*(\d(?:\.\d)?)\s*/\s*5", str(x))
    return float(m.group(1)) if m else np.nan


def parse_cost(x):
    """'1,200' -> 1200.0 ; NaN -> NaN."""
    if pd.isna(x):
        return np.nan
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return np.nan


def clean_zomato(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw Kaggle dataframe -> one clean row per restaurant."""
    df = raw.copy()
    df = df.rename(columns={"approx_cost(for two people)": "cost",
                            "listed_in(type)": "listed_type",
                            "listed_in(city)": "listed_city"})
    df["rating"] = df["rate"].apply(parse_rate)
    df["cost"] = df["cost"].apply(parse_cost)
    df["online_order"] = (df["online_order"].str.strip().str.lower() == "yes").astype(int)
    df["book_table"] = (df["book_table"].str.strip().str.lower() == "yes").astype(int)

    # The raw file has one row per (restaurant x listing category x city page), so the
    # same restaurant appears many times. Keep one row per restaurant (most votes).
    df = (df.sort_values("votes", ascending=False)
            .drop_duplicates(subset=["name", "address"], keep="first")
            .reset_index(drop=True))

    df["location"] = df["location"].fillna("Unknown").str.strip()
    df["rest_type"] = df["rest_type"].fillna("Unknown").str.strip()
    df["cuisines"] = df["cuisines"].fillna("").str.strip()
    # Median-impute cost per location, fall back to global median
    df["cost"] = df["cost"].fillna(df.groupby("location")["cost"].transform("median"))
    df["cost"] = df["cost"].fillna(df["cost"].median())
    df["log_cost"] = np.log1p(df["cost"])
    df["log_votes"] = np.log1p(df["votes"])
    df["cuisine_list"] = df["cuisines"].apply(split_cuisines)
    df["n_cuisines"] = df["cuisine_list"].apply(len)
    df["main_rest_type"] = df["rest_type"].str.split(",").str[0].str.strip()
    return df


def split_cuisines(s):
    return [c.strip() for c in str(s).split(",") if c.strip()]


# --------------------------------------------------------------------------
# Feature engineering (schema-based so the app can rebuild identical columns)
# --------------------------------------------------------------------------
def make_schema(df, n_loc=20, n_cuisine=15, n_rt=10):
    """Decide which categories become one-hot columns (learned from TRAIN data only)."""
    top_loc = df["location"].value_counts().head(n_loc).index.tolist()
    top_rt = df["main_rest_type"].value_counts().head(n_rt).index.tolist()
    all_c = pd.Series([c for lst in df["cuisine_list"] for c in lst])
    top_c = all_c.value_counts().head(n_cuisine).index.tolist()
    return {"locations": top_loc, "rest_types": top_rt, "cuisines": top_c}


def build_features(df, schema, include_votes=False):
    """Clean dataframe (needs cost, cuisine_list, location, main_rest_type,
    online_order, book_table [, votes]) -> numeric feature matrix."""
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


def make_user_row(cost, cuisines, location, rest_type, online_order, book_table, votes=0):
    """Used by the Streamlit app: turn form inputs into a one-row 'clean' dataframe."""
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


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, y_score=None):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, confusion_matrix, roc_auc_score)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall (Sensitivity)": recall_score(y_true, y_pred),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y_true, y_pred),
    }
    if y_score is not None:
        out["ROC-AUC"] = roc_auc_score(y_true, y_score)
    return out


def regression_metrics(y_true, y_pred):
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Correlation": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }
