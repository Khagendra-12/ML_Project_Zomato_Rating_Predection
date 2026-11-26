"""Streamlit front end for the brand-disjoint Zomato research models."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from market_explorer import render_market_explorer
from research_features import COORDINATES, intervals, predict_rating, stack_predict

ROOT = Path(__file__).resolve().parent
RESEARCH = 'outputs/research/'
STRETCH = {'width': 'stretch'}
st.set_page_config(page_title='Zomato Restaurant Intelligence', layout='wide')


@st.cache_resource
def load_artifacts(modified_ns):
    return joblib.load(ROOT / 'models/research.joblib')


@st.cache_data
def cached_csv(path, modified_ns):
    return pd.read_csv(path)


def read_csv(path):
    full = ROOT / path
    return cached_csv(full, full.stat().st_mtime_ns) if full.exists() else None


def show_img(name, caption=None, directory=RESEARCH):
    path = ROOT / directory / f'{name}.png'
    if path.exists():
        st.image(str(path), caption=caption, **STRETCH)


def table(name):
    data = read_csv(RESEARCH + name)
    if data is not None:
        st.dataframe(data, hide_index=True, **STRETCH)
    return data


st.title('Zomato Restaurant Intelligence')
bundle = ROOT / 'models/research.joblib'
artifacts = None
load_error = None
if bundle.exists():
    try:
        artifacts = load_artifacts(bundle.stat().st_mtime_ns)
    except (ImportError, AttributeError, ValueError, OSError) as error:
        load_error = str(error)

meta = artifacts['meta'] if artifacts else {'cuisines': []}
if artifacts:
    st.caption(f"{meta['source']} · {meta['rated']:,} rated outlets · {meta['regressor']} · {meta['classifier']}")
else:
    st.caption('Explore saved results and restaurant listings.')
tab_pred, tab_market, tab_models, tab_seg, tab_cold, tab_rules, tab_chd = st.tabs(
    ['Predict', 'Market Explorer', 'Model results', 'Segments', 'Cold start', 'Cuisine rules', 'Chandigarh'])

with tab_pred:
    if not artifacts:
        st.info('Run python train_research.py to enable predictions.')
        if load_error:
            st.error(f'Model load failed. {load_error}')
    else:
        reg, clf = artifacts['regressor'], artifacts['classifier']
        c1, c2, c3 = st.columns(3)
        with c1:
            cost = st.number_input('Cost for two (₹)', min_value=0, value=500, step=50)
            count = st.number_input('Brand outlet count', min_value=1, value=1, step=1)
            online = st.checkbox('Online ordering', value=True)
            book = st.checkbox('Table booking')
        with c2:
            cuisines = st.multiselect('Cuisines', meta['cuisines'],
                                      default=[c for c in ('North Indian', 'Chinese') if c in meta['cuisines']])
            rest_type = st.multiselect('Restaurant types', meta['rest_types'])
            listed_type = st.selectbox('Listing type', [''] + [t for t in meta['listed_types'] if t],
                                       format_func=lambda s: s or 'Unknown')
        with c3:
            location = st.selectbox('Bangalore locality', meta['locations'],
                                    format_func=lambda s: s or 'Unknown')
            coords = dict.fromkeys(COORDINATES, np.nan)
            if meta['coordinate_fraction'] and st.checkbox('Enter known coordinates'):
                coords['lat'] = st.number_input('Latitude', 12.5, 13.5, 12.97, format='%.5f')
                coords['lon'] = st.number_input('Longitude', 77.0, 78.2, 77.59, format='%.5f')
                coords['restaurants_1km'] = st.number_input('Other mapped outlets within 1 km',
                                                            min_value=0, value=None, step=1)
        row = pd.DataFrame([{
            'cost': cost, 'cuisines': ', '.join(cuisines), 'rest_type': ', '.join(rest_type),
            'listed_type': listed_type, 'location': location, 'brand_outlet_count': count,
            'online_order': int(online), 'book_table': int(book), **coords,
        }])
        predict = stack_predict if meta['stack'] else predict_rating
        prediction = predict(reg, row)
        low, high = intervals(prediction, meta['radius'])
        raw = clf.predict_proba(row)[:, 1]
        p = artifacts['calibrator'].predict_proba(raw.reshape(-1, 1))[0, 1]
        segment = artifacts['segments'].predict(row)[0] + 1
        m1, m2, m3 = st.columns(3)
        m1.metric('Predicted rating', f'{prediction[0]:.2f} / 5')
        m2.metric('Probability of rating ≥ 4.0', f'{p:.0%}')
        m3.metric('Profile segment', int(segment))
        st.caption(f'90% conformal interval {low[0]:.2f}–{high[0]:.2f} · Coverage may vary for new outlets.')
        grid = np.arange(100, 3100, 100)
        sweep = pd.concat([row] * len(grid), ignore_index=True).assign(cost=grid)
        st.subheader('Predicted rating by cost')
        st.line_chart(pd.DataFrame({'Cost for two (₹)': grid, 'Predicted rating': predict(reg, sweep)}),
                      x='Cost for two (₹)', y='Predicted rating')

with tab_market:
    render_market_explorer()

with tab_models:
    st.subheader('Repeated brand-grouped cross-validation')
    table('cv.csv')
    st.subheader('Profile-only held-out results')
    table('heldout.csv')
    show_img('classification')
    st.subheader('SHAP feature attribution')
    show_img('shap')
    reviews = read_csv(RESEARCH + 'review_experiment.csv')
    if reviews is not None:
        st.subheader('Post-opening review-text experiment')
        st.caption('The comparison uses the same reviewed outlets for all models. Reviews are available after opening.')
        if 'CV RMSE' in reviews and reviews['CV RMSE'].notna().any():
            best = reviews.loc[reviews['CV RMSE'].idxmin()]
            st.metric('Held-out R² of best CV model', f"{best['R²']:.4f}")
            st.caption(f"{best['Model']} · {int(best['Test']):,} held-out reviewed outlets")
        st.dataframe(reviews, hide_index=True, **STRETCH)

with tab_seg:
    st.subheader('Profile clustering')
    st.caption('KMeans assigns the app’s segments. The benchmark reports silhouette, '
               'Davies–Bouldin, noise coverage and stability for all three methods.')
    table('clustering.csv')
    data = read_csv(RESEARCH + 'segments.csv')
    if data is not None:
        overview = data.groupby('Segment')['cost'].agg(Outlets='size', Median_cost='median')
        st.dataframe(overview, **STRETCH)
        choice = st.selectbox('Segment', sorted(data['Segment'].unique()))
        st.dataframe(data[data['Segment'] == choice].head(50), hide_index=True, **STRETCH)

with tab_cold:
    st.subheader('Unrated outlets')
    data = read_csv(RESEARCH + 'cold_start.csv')
    if data is not None and len(data):
        st.dataframe(data.head(100), hide_index=True, **STRETCH)
        st.download_button('Download all predictions', data.to_csv(index=False),
                           'cold_start.csv', 'text/csv')
    else:
        st.info('Unrated outlet predictions appear after training with the full Kaggle CSV.')

with tab_rules:
    st.subheader("Which cuisines go together? (Apriori)")
    rules = read_csv("outputs/association_rules.csv")
    show_img("assoc_network", directory="outputs/")
    if rules is not None:
        pick = st.selectbox("Find rules that involve a cuisine", ["(show all)"] + meta["cuisines"])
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
        if len(sub):
            st.map(sub[["lat", "lon"]], zoom=11)
        else:
            st.info("Select a place type to show it on the map.")
        cu = osm["cuisine"].fillna("").str.split(";").explode().str.strip().str.replace("_", " ").str.title()
        cu = cu[cu != ""].value_counts().head(12)
        if len(cu):
            st.markdown("##### Most common cuisines in Chandigarh (OSM tags)")
            st.bar_chart(cu)
        st.caption("OSM has no ratings, so these places are not scored by the Bangalore model. They demonstrate API data collection and cuisine integration.")