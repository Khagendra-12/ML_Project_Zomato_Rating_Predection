"""
Zomato Restaurant Intelligence: Streamlit demo app.

Run from the project root (after running the notebook once):
    streamlit run app.py
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils import make_user_row, build_features

# Works on old and new Streamlit versions ("width=stretch" only exists in newer releases)
try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _v = (99, 0)
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

st.set_page_config(page_title="Zomato Restaurant Intelligence", page_icon="🍽️", layout="wide")

# ----------------------------------------------------------------------------
# Load artifacts (created by the notebook)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    meta = json.load(open("models/meta.json"))
    reg = joblib.load("models/regressor.joblib")
    clf = joblib.load("models/classifier.joblib")
    clu = joblib.load("models/clusterer.joblib")
    return meta, reg, clf, clu

@st.cache_data
def read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None

def show_img(name, caption=None):
    p = f"outputs/{name}.png"
    if os.path.exists(p):
        st.image(p, caption=caption, **STRETCH)

if not os.path.exists("models/meta.json"):
    st.error("Model files not found. Run the notebook `zomato_ml_project.ipynb` first (Kernel → Restart & Run All).")
    st.stop()

meta, reg, clf, clu = load_artifacts()
schema = meta["schema"]

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🍽️ Zomato Restaurant Intelligence")
st.caption(f"Trained on {meta['n_restaurants']:,} Bangalore restaurants ({meta['n_rated']:,} with ratings) · "
           f"Regression: {meta['best_regressor']} · Classification: {meta['best_classifier']} (calibrated) · Clustering: Ward hierarchical")

tab_pred, tab_models, tab_seg, tab_rules, tab_chd = st.tabs(
    ["🔮 Predict", "📈 Model results", "🧩 Segments", "🔗 Cuisine rules", "🗺️ Chandigarh (API data)"])

# ----------------------------------------------------------------------------
# Tab 1: Predict
# ----------------------------------------------------------------------------
with tab_pred:
    st.subheader("Describe a restaurant")
    c1, c2, c3 = st.columns(3)
    with c1:
        cost = st.slider("Cost for two (₹)", 100, 4000, int(meta["cost_median"]), step=50)
        online = st.checkbox("Online ordering", value=True)
        book = st.checkbox("Table booking", value=False)
    with c2:
        cuisines = st.multiselect("Cuisines", meta["cuisines"], default=["North Indian", "Chinese"])
        rest_type = st.selectbox("Restaurant type", meta["rest_types"], index=meta["rest_types"].index("Casual Dining") if "Casual Dining" in meta["rest_types"] else 0)
    with c3:
        default_loc = "Indiranagar" if "Indiranagar" in meta["locations"] else meta["locations"][0]
        location = st.selectbox("Location (Bangalore area)", meta["locations"], index=meta["locations"].index(default_loc))
        votes = st.number_input("Votes so far (only used for the segment)", min_value=0, value=int(meta["votes_median"]), step=10,
                                help="The rating models do NOT use votes (a new restaurant has none). Votes are only used to place it in a segment.")

    if not cuisines:
        st.warning("Pick at least one cuisine.")
    else:
        row = make_user_row(cost, cuisines, location, rest_type, online, book, votes)
        X = build_features(row, schema)
        rating = float(np.clip(reg.predict(X)[0], 1.0, 5.0))
        p_high = float(clf.predict_proba(X)[0, 1])
        is_high = p_high >= meta["threshold"]

        Z = clu["scaler"].transform(pd.DataFrame([[rating, np.log1p(cost), np.log1p(votes)]], columns=clu["features"]))
        seg = int(np.argmin(((clu["centroids"] - Z) ** 2).sum(axis=1)))

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted rating", f"{rating:.2f} / 5", help=f"Typical error about ±{meta['reg_metrics']['RMSE']:.2f} rating points (test RMSE).")
        m2.metric("Chance of being rated ≥ 4.0", f"{p_high:.0%}", delta="likely high-rated" if is_high else "probably below 4.0",
                  delta_color="normal" if is_high else "off")
        parts = clu["names"][seg].split(" · ")
        m3.metric("Segment", f"{parts[0]} · {parts[-1].split(' (#')[0]}")
        st.caption(f"Full segment label: **{clu['names'][seg]}**")
        st.progress(min(max((rating - 1) / 4, 0), 1.0), text=f"Rating position on a 1 to 5 scale ({rating:.2f})")

        st.markdown("##### What if the price changed? (everything else kept the same)")
        grid = np.arange(100, 3001, 100)
        rows = pd.concat([make_user_row(c, cuisines, location, rest_type, online, book, votes) for c in grid], ignore_index=True)
        Xg = build_features(rows, schema)
        sweep = pd.DataFrame({"Predicted rating": np.clip(reg.predict(Xg), 1, 5)}, index=pd.Index(grid, name="Cost for two (₹)"))
        st.line_chart(sweep, height=220)
        st.info("This model learns from restaurant *facts* only. It cannot see food quality, service or hygiene, "
                f"so treat the rating as an estimate (R² ≈ {meta['reg_metrics']['R2']:.2f}), not a verdict.")

# ----------------------------------------------------------------------------
# Tab 2: Model results
# ----------------------------------------------------------------------------
with tab_models:
    st.subheader("Regression: predicting the rating")
    r = read_csv("outputs/regression_results.csv")
    if r is not None:
        st.dataframe(r.set_index("Model"), **STRETCH)
    show_img("regression_best")
    st.subheader("Classification: rated ≥ 4.0 or not")
    c = read_csv("outputs/classification_results_with_mlp.csv")
    if c is not None:
        st.dataframe(c.rename(columns={"Unnamed: 0": "Model"}).set_index("Model"), **STRETCH)
    a, b = st.columns(2)
    with a:
        show_img("roc_curves")
    with b:
        show_img("feature_importance")
    show_img("confusion_matrices")
    st.subheader("⚠ Why votes are excluded (leakage)")
    v = read_csv("outputs/votes_ablation.csv")
    if v is not None:
        st.dataframe(v, **STRETCH, hide_index=True)
    st.subheader("Neural network training")
    show_img("dl_curves")

# ----------------------------------------------------------------------------
# Tab 3: Segments
# ----------------------------------------------------------------------------
with tab_seg:
    st.subheader("Restaurant segments (hierarchical clustering on rating, cost, popularity)")
    prof = read_csv("outputs/cluster_profile.csv")
    if prof is not None:
        st.dataframe(prof.set_index("segment"), **STRETCH)
    show_img("clusters_hierarchical")
    with st.expander("Dendrogram and DBSCAN"):
        show_img("dendrogram")
        show_img("clusters_dbscan")
    data = read_csv("outputs/rated_restaurants_segmented.csv")
    if data is not None:
        st.markdown("##### Browse restaurants in a segment")
        choice = st.selectbox("Segment", sorted(data["segment_name"].unique()))
        st.dataframe(data[data["segment_name"] == choice].sort_values("votes", ascending=False).head(25), hide_index=True, **STRETCH)

# ----------------------------------------------------------------------------
# Tab 4: Association rules
# ----------------------------------------------------------------------------
with tab_rules:
    st.subheader("Which cuisines go together? (Apriori)")
    rules = read_csv("outputs/association_rules.csv")
    show_img("assoc_network")
    if rules is not None:
        pick = st.selectbox("Find rules that involve a cuisine", ["(show all)"] + meta["cuisines"][:30])
        view = rules if pick == "(show all)" else rules[rules["rule"].str.contains(pick, regex=False)]
        st.dataframe(view, hide_index=True, **STRETCH)
        st.caption("Support = share of restaurants with the combination · Confidence = P(right side | left side) · Lift > 1 = appears together more than chance.")

# ----------------------------------------------------------------------------
# Tab 5: Chandigarh (OpenStreetMap API)
# ----------------------------------------------------------------------------
with tab_chd:
    st.subheader("Data collected via the OpenStreetMap API")
    osm = read_csv("data/chandigarh_osm.csv")
    if osm is None:
        st.info("Run `python scripts/collect_chandigarh_osm.py` to collect the Chandigarh data, then refresh this page.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Places collected", f"{len(osm):,}")
        k2.metric("With a name", f"{(osm['name'].fillna('') != '').sum():,}")
        k3.metric("With cuisine tag", f"{(osm['cuisine'].fillna('') != '').sum():,}")
        amen = st.multiselect("Place type", sorted(osm["amenity"].dropna().unique()), default=sorted(osm["amenity"].dropna().unique()))
        sub = osm[osm["amenity"].isin(amen)]
        st.map(sub.rename(columns={"lon": "lon", "lat": "lat"})[["lat", "lon"]], zoom=11)
        cu = osm["cuisine"].fillna("").str.split(";").explode().str.strip().str.replace("_", " ").str.title()
        cu = cu[cu != ""].value_counts().head(12)
        if len(cu):
            st.markdown("##### Most common cuisines in Chandigarh (OSM tags)")
            st.bar_chart(cu)
        st.caption("OSM has no ratings, so these places are not scored by the Bangalore model. They demonstrate API data collection and cuisine integration.")