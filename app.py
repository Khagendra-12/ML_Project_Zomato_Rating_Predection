"""Streamlit front end for the Zomato restaurant-rating project.

Every page starts with the question it answers, then the inputs, then the results.
Run: streamlit run app.py   (models/research.pkl comes from zomato_ml_project.ipynb)
"""
import pickle
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/research'
BUNDLE = ROOT / 'models/research.pkl'          # written by §10 of zomato_ml_project.ipynb
CATALOG = OUT / 'segments.csv'
RAW = ROOT / 'data/zomato.csv'
COORDINATES = ['lat', 'lon', 'restaurants_1km']
RED, BLUE, MUTED = '#E03546', '#256FA8', '#696969'

st.set_page_config(page_title='Zomato Restaurant Buddy', page_icon='🍽️', layout='wide',
                   initial_sidebar_state='expanded')

st.markdown('''<style>
.block-container {max-width: 1240px;}
[data-testid="stSidebar"] {border-right:1px solid #EFEFF1;}
[data-testid="stNavSectionHeader"] {color:#E03546 !important; font-weight:700 !important; letter-spacing:.05em;}
[data-testid="stSidebarNavLink"] span {font-size:15px !important;}
[data-testid="stSidebarNavLink"][aria-current="page"] {background:#FFF1F2 !important;}
[data-testid="stSidebarNavLink"][aria-current="page"] span {color:#E03546 !important; font-weight:600 !important;}
.tech {display:inline-block; margin-top:6px; font-size:14px !important; color:#5F5F5F;}
.card-t {font-size:22px !important; font-weight:700; color:#1C1C1C; margin:0 0 6px !important;}
[data-testid="stWidgetLabel"] p {font-size:16px !important; font-weight:600 !important;}
[data-testid="stMain"] [data-testid="stTab"] p {font-size:16px !important; font-weight:600 !important;}
.hero {background:linear-gradient(115deg,#E03546 0%,#F2737D 100%); border-radius:20px; padding:22px 28px;
       display:flex; gap:20px; align-items:center; margin:6px 0 18px !important;}
.hero-icon {font-size:38px !important; background:rgba(255,255,255,.2); border-radius:50%; width:70px; height:70px;
            display:flex; align-items:center; justify-content:center; flex:none;}
.hero-q {color:#fff; font-size:28px !important; font-weight:700; line-height:1.25 !important; margin:0 !important;}
.hero-a {color:#fff; font-size:16px !important; margin:6px 0 0 !important; opacity:.95;}
.step {display:flex; gap:14px; align-items:center; margin:28px 0 10px !important;}
.step .num {background:#E03546; color:#fff; border-radius:50%; width:40px; height:40px; display:flex;
            align-items:center; justify-content:center; font-weight:700; font-size:18px !important; flex:none;}
.step-t {font-size:22px !important; font-weight:700; margin:0 !important; color:#1C1C1C;}
.step-l {font-size:15px !important; margin:0 !important; color:#5F5F5F;}
.oneliner {background:#FFF1F2; border-left:4px solid #E03546; padding:10px 14px; border-radius:10px;
           color:#3D3D3D; font-size:15px !important; margin:4px 0 14px !important;}
.badge {display:inline-flex; align-items:center; gap:6px; color:#fff; font-weight:700; border-radius:12px;
        padding:6px 16px; font-size:40px !important; line-height:1.2 !important;}
.chip {display:inline-block; border:1.5px solid #9C9C9C; border-radius:8px; padding:3px 12px;
       margin:3px 6px 3px 0 !important; font-size:14px !important; color:#1C1C1C; background:#fff;}
.tile-k {font-size:13px !important; font-weight:600; color:#E03546; text-transform:uppercase; letter-spacing:.04em; margin:0 !important;}
.tile-v {font-size:30px !important; font-weight:700; color:#1C1C1C; margin:2px 0 0 !important; line-height:1.2 !important;}
.tile-s {font-size:14px !important; color:#5F5F5F; margin:2px 0 0 !important;}
.bar {height:12px; background:#F1F1F3; border-radius:6px; overflow:hidden; margin:10px 0 4px !important;}
.bar > div {height:100%; background:#E03546; border-radius:6px;}
@media (max-width: 640px) {.hero {padding:16px;} .hero-q {font-size:22px !important;} .hero-icon {display:none;}}
</style>''', unsafe_allow_html=True)


# ---------------------------------------------------------------- UI building blocks
def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def hero(icon, question, answer):
    """Red banner: the question this page answers + one line on how."""
    html(f'<div class="hero"><div class="hero-icon">{icon}</div><div>'
         f'<p class="hero-q">{question}</p><p class="hero-a">{answer}</p></div></div>')


def step(number, title, line):
    html(f'<div class="step"><span class="num">{number}</span><div>'
         f'<p class="step-t">{title}</p><p class="step-l">{line}</p></div></div>')


def explain(line, technique=None):
    extra = f'<br><span class="tech">🧠 <b>Technique:</b> {technique}</span>' if technique else ''
    html(f'<p class="oneliner">💡 {line}{extra}</p>')


def tile(label, value, sub=''):
    with st.container(border=True):
        html(f'<p class="tile-k">{label}</p><p class="tile-v">{value}</p><p class="tile-s">{sub}</p>')


def chips(items):
    html(''.join(f'<span class="chip">{item}</span>' for item in items))


def rating_badge(value):
    color = '#1C7C33' if value >= 4 else '#3AA655' if value >= 3.5 else '#D9822B'
    return f'<span class="badge" style="background:{color}">{value:.1f} ★</span>'


def show(chart, height=None):
    chart = chart.properties(height=height) if height else chart
    st.altair_chart(chart.configure_view(stroke=None).configure_axis(
        labelColor=MUTED, titleColor=MUTED, gridColor='#EEEEEE', domainColor='#D4D4D8', labelFontSize=12,
    ).configure_axisY(labelLimit=260), width='stretch')


def hbar(data, x, y, title, color=RED, fmt=',.0f', sort='-x'):
    """Single-series horizontal bars (no legend needed: the axis title names it)."""
    chart = alt.Chart(data).mark_bar(color=color, cornerRadiusEnd=4, height={'band': 0.7}).encode(
        x=alt.X(f'{x}:Q', title=title), y=alt.Y(f'{y}:N', sort=sort, title=None),
        tooltip=[alt.Tooltip(f'{y}:N'), alt.Tooltip(f'{x}:Q', format=fmt)])
    show(chart, max(140, 30 * len(data)))


def error_bars(rows, metric, title, color):
    """Mean ± SD bars for the CV table."""
    data = rows.assign(Low=rows['Mean'] - rows['SD'], High=rows['Mean'] + rows['SD'])
    base = alt.Chart(data).encode(y=alt.Y('Model:N', sort='x', title=None))
    bars = base.mark_bar(color=color, cornerRadiusEnd=4, height={'band': 0.7}).encode(
        x=alt.X('Mean:Q', title=title, scale=alt.Scale(zero=True)),
        tooltip=['Model', alt.Tooltip('Mean:Q', format='.4f'), alt.Tooltip('SD:Q', format='.4f')])
    whiskers = base.mark_rule(color='#1C1C1C', strokeWidth=1.5).encode(x='Low:Q', x2='High:Q')
    show(bars + whiskers, max(140, 34 * len(data)))


# ---------------------------------------------------------------- helpers shared with the notebooks
def labels(value):
    return [part.strip() for part in str(value).split(',') if part.strip()] if pd.notna(value) else []


def normalize_brand(name):
    if pd.isna(name):
        return ""
    name = str(name).casefold().strip()
    name = re.sub(r"[^\w\s]", "", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def predict_rating(model, X):
    return np.clip(model.predict(X), 1, 5)


def intervals(predictions, radius):
    return np.maximum(1, predictions - radius), np.minimum(5, predictions + radius)


def stack_predict(stack, X):
    bases, ridge = stack
    matrix = np.column_stack([base.predict(X) for base in bases])
    return np.clip(ridge.predict(matrix), 1, 5)


# ---------------------------------------------------------------- Market Explorer logic (= market_explorer.ipynb)
def read_catalog(path=CATALOG):
    frame = pd.read_csv(path)
    frame['location'] = frame['location'].fillna('').str.strip()
    frame['cuisine_tags'] = frame['cuisines'].map(
        lambda value: frozenset(tag.casefold() for tag in labels(value)))
    return frame


def has_cuisine(frame, cuisine):
    return frame['cuisine_tags'].map(lambda tags: cuisine.casefold() in tags)


def locality_summary(frame, cuisine, budget):
    base = frame[frame['location'].ne('')].copy()
    match = has_cuisine(base, cuisine)
    base['cuisine_match'] = match
    base['budget_match'] = match & base['cost'].between(*budget)
    base['match_cost'] = base['cost'].where(match)
    result = base.groupby('location').agg(
        Listed_outlets=('location', 'size'),
        Cuisine_outlets=('cuisine_match', 'sum'),
        Cuisine_and_budget=('budget_match', 'sum'),
        Cuisine_median_cost=('match_cost', 'median'),
    )
    result['Cuisine_share_pct'] = (100 * result['Cuisine_outlets'] / result['Listed_outlets']).round(1)
    return result.reset_index().rename(columns={'location': 'Locality'})


def cuisine_comparison(frame, cuisines, budget):
    rows = []
    for cuisine in cuisines:
        matched = frame[has_cuisine(frame, cuisine)]
        rows.append({'Cuisine': cuisine, 'Listed outlets': len(matched),
                     'In budget': int(matched['cost'].between(*budget).sum()),
                     'Median cost for two': matched['cost'].median(),
                     'With known cost': int(matched['cost'].notna().sum()),
                     'Known localities': matched.loc[matched['location'].ne(''), 'location'].nunique()})
    return pd.DataFrame(rows)


def cuisine_pairings(catalog, cuisine, locality):
    counts = catalog['cuisine_tags'].explode().value_counts()
    matching = catalog[has_cuisine(catalog, cuisine)]
    partners = matching['cuisine_tags'].explode().value_counts().drop(cuisine.casefold(), errors='ignore')
    result = pd.DataFrame({'Co-listings': partners})
    result.index.name = 'Companion cuisine'
    result['Share of selected cuisine (%)'] = (100 * partners / len(matching)).round(1)
    result['Lift'] = (partners / len(matching) / (counts.reindex(partners.index) / len(catalog))).round(2)
    if locality:
        local = matching[matching['location'].eq(locality)]['cuisine_tags'].explode().value_counts()
        result['Local co-listings'] = local.reindex(result.index, fill_value=0)
        result = result[result['Local co-listings'].gt(0)].sort_values(
            ['Local co-listings', 'Co-listings'], ascending=False)
    return result.head(12).reset_index()


def dish_mentions(path, cuisine, locality):
    """Count distinct outlet records mentioning each dish in Kaggle's dish_liked field."""
    columns = ['name', 'address', 'location', 'cuisines', 'dish_liked']
    matches = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=5000):
        if locality:
            chunk = chunk[chunk['location'].fillna('').str.strip().eq(locality)]
        mask = chunk['cuisines'].map(lambda value: cuisine.casefold() in
                                    {tag.casefold() for tag in labels(value)})
        matches.append(chunk.loc[mask & chunk['dish_liked'].notna(), ['name', 'address', 'dish_liked']])
    records = pd.concat(matches, ignore_index=True)
    records['outlet'] = records['name'].map(normalize_brand) + '|' + (
        records['address'].fillna('').str.strip().str.casefold())
    incomplete = records['name'].isna() | records['address'].isna()
    records.loc[incomplete, 'outlet'] = '__row_' + records.index[incomplete].astype(str)
    records['Dish idea'] = records['dish_liked'].map(
        lambda value: [dish.casefold() for dish in labels(value)])
    pairs = records.explode('Dish idea').dropna(subset=['Dish idea']).drop_duplicates(
        ['outlet', 'Dish idea'])
    result = pairs['Dish idea'].value_counts().head(12).rename('Outlets mentioning dish').reset_index()
    result['Dish idea'] = result['Dish idea'].str.title()
    return result


# ---------------------------------------------------------------- data loading (cached)
@st.cache_resource
def load_artifacts(modified_ns):
    with open(BUNDLE, 'rb') as file:
        return pickle.load(file)


@st.cache_data
def read_csv(path, modified_ns):
    return pd.read_csv(path)


def report(name):
    path = OUT / name
    return read_csv(path, path.stat().st_mtime_ns) if path.exists() else None


@st.cache_data
def load_catalog(_segment_model, catalog_ns, bundle_ns):
    """Directory with segments assigned by the loaded KMeans model, so descriptions match predictions."""
    catalog = read_catalog(CATALOG)
    if _segment_model is not None:
        catalog['Segment'] = _segment_model.predict(catalog) + 1
    return catalog


@st.cache_data
def segment_profiles(catalog):
    rows = []
    for segment, group in catalog.groupby('Segment'):
        cuisines = group['cuisines'].map(labels).explode().value_counts().head(3).index.tolist()
        kinds = group['rest_type'].map(labels).explode().value_counts().head(1).index.tolist()
        areas = group.loc[group['location'].ne(''), 'location'].value_counts().head(1).index.tolist()
        rows.append({'Segment': int(segment), 'Outlets': len(group), 'Median cost (₹)': group['cost'].median(),
                     'Top cuisines': ', '.join(cuisines), 'Main type': kinds[0] if kinds else '—',
                     'Biggest area': areas[0] if areas else '—'})
    return pd.DataFrame(rows).set_index('Segment')


@st.cache_data
def read_dishes(path, modified_ns, cuisine, scope):
    return dish_mentions(path, cuisine, scope)


artifacts, load_error = None, None
if BUNDLE.exists():
    try:
        artifacts = load_artifacts(BUNDLE.stat().st_mtime_ns)
    except (ImportError, AttributeError, ValueError, OSError, pickle.UnpicklingError) as error:
        load_error = str(error)
meta = artifacts['meta'] if artifacts else {'cuisines': []}
catalog = load_catalog(artifacts['segments'] if artifacts else None, CATALOG.stat().st_mtime_ns,
                       BUNDLE.stat().st_mtime_ns if artifacts else 0) if CATALOG.exists() else None


def need_model():
    st.info('Run zomato_ml_project.ipynb (or set DEMO = True in it) to create models/research.pkl.')
    if load_error:
        st.error(f'Model load failed: {load_error}')


# ---------------------------------------------------------------- pages
def page_rating():
    hero('🔮', 'What rating will a restaurant get?',
         'One model, two uses: describe the restaurant you plan to open, or look up restaurants already '
         'listed as "NEW" that have no rating yet (the cold-start problem).')
    mine, listed = st.tabs(['🍽️ My new restaurant', '🆕 Listed NEW restaurants (cold start)'])
    with mine:
        page_predict()
    with listed:
        page_cold_start()


def page_predict():
    explain('Describe your restaurant. Three models answer in order: the rating (regression), '
            'the chance of 4.0+ (classification) and the group of similar restaurants (clustering).')
    if not artifacts:
        return need_model()
    reg, clf = artifacts['regressor'], artifacts['classifier']

    inputs, results = st.columns([3, 2], gap='large')
    with inputs, st.container(border=True):
        html('<p class="card-t">🍽️ Select your restaurant</p>')
        c1, c2 = st.columns(2, gap='large')
        with c1:
            cost = st.slider('Cost for two (₹)', 100, 3000, 500, step=50)
            count = st.slider('Number of outlets (branches)', 1, 50, 1)
            location = st.selectbox('Bengaluru locality', meta['locations'], format_func=lambda s: s or 'Unknown',
                                    index=meta['locations'].index('BTM') if 'BTM' in meta['locations'] else 0)
            online = st.toggle('Online ordering', value=True)
            book = st.toggle('Table booking')
        with c2:
            cuisines = st.multiselect('Cuisines', meta['cuisines'],
                                      default=[c for c in ('North Indian', 'Chinese') if c in meta['cuisines']])
            # Only show inputs the loaded model was trained with (the demo export has no type columns).
            rest_type = st.multiselect('Restaurant type', meta['rest_types'],
                                       default=[t for t in ('Casual Dining',) if t in meta['rest_types']]
                                       ) if meta['rest_types'] else []
            listed = [t for t in meta['listed_types'] if t]
            listed_type = st.selectbox('Listed as (Zomato category)', [''] + listed,
                                       format_func=lambda s: s or 'Not sure') if listed else ''
            coords = dict.fromkeys(COORDINATES, np.nan)
            if meta['coordinate_fraction'] and st.toggle('I know the coordinates'):
                coords['lat'] = st.number_input('Latitude', 12.5, 13.5, 12.97, format='%.5f')
                coords['lon'] = st.number_input('Longitude', 77.0, 78.2, 77.59, format='%.5f')
                coords['restaurants_1km'] = st.number_input('Other outlets within 1 km', min_value=0,
                                                            value=None, step=1)
        shap = report('shap_importance.csv')
        if shap is not None:
            names = {'location_target_mean': 'locality', 'cost': 'cost', 'book_table': 'table booking',
                     'online_order': 'online ordering', 'brand_outlet_count': 'number of outlets'}
            top = [names.get(f, f.split('=')[-1]) for f in shap['feature'].head(5)]
            st.caption(f"Inputs that move the rating most (SHAP): {', '.join(top)}.")

    row = pd.DataFrame([{
        'cost': cost, 'cuisines': ', '.join(cuisines), 'rest_type': ', '.join(rest_type),
        'listed_type': listed_type, 'location': location, 'brand_outlet_count': count,
        'online_order': int(online), 'book_table': int(book), **coords,
    }])
    predict = stack_predict if meta['stack'] else predict_rating
    rating = float(predict(reg, row)[0])
    low, high = (float(v[0]) for v in intervals(np.array([rating]), meta['radius']))
    raw = clf.predict_proba(row)[:, 1]
    chance = float(artifacts['calibrator'].predict_proba(raw.reshape(-1, 1))[0, 1])
    segment = int(artifacts['segments'].predict(row)[0] + 1)

    profile = segment_profiles(catalog).loc[segment] if catalog is not None else None
    with results:
        html('<p class="card-t">⚡ Live prediction</p>')
        tile('① Regression · rating', f'{rating:.2f} / 5', f'likely {low:.1f} – {high:.1f}')
        tile('② Classification · 4.0+', f'{chance:.0%} chance', f"city average {meta['prevalence']:.0%}")
        tile('③ Clustering · group', f'Segment {segment} of 6',
             f"{profile['Top cuisines']}" if profile is not None else '')

    step(1, 'What rating will it get?',
         f"The {meta['regressor']} regression model predicts a rating from 1 to 5; "
         'the range covers 90% of unseen brands (conformal prediction).')
    left, right = st.columns([1, 2], gap='large')
    with left:
        html(f'<div style="margin-top:12px">{rating_badge(rating)}</div>')
        html(f'<p class="tile-s" style="margin-top:12px">90% range: <b>{low:.2f} – {high:.2f}</b></p>')
        st.caption('Most Bengaluru ratings sit between 3.2 and 4.2, so small differences matter.')
    with right:
        grid = np.arange(100, 3050, 50)
        sweep = pd.concat([row] * len(grid), ignore_index=True).assign(cost=grid)
        curve = pd.DataFrame({'Cost for two (₹)': grid, 'Predicted rating': predict(reg, sweep)})
        line = alt.Chart(curve).mark_line(color=RED, strokeWidth=2).encode(
            x=alt.X('Cost for two (₹):Q'), y=alt.Y('Predicted rating:Q', scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip('Cost for two (₹):Q', format=',.0f'),
                     alt.Tooltip('Predicted rating:Q', format='.2f')])
        here = alt.Chart(pd.DataFrame({'Cost for two (₹)': [cost], 'Predicted rating': [rating]})).mark_point(
            filled=True, size=140, color=RED, stroke='white', strokeWidth=2).encode(
            x='Cost for two (₹):Q', y='Predicted rating:Q')
        st.markdown('**How the predicted rating changes with price** (everything else kept the same)')
        show(line + here, 260)

    step(2, 'Will it reach 4.0 or higher?',
         f"The {meta['classifier']} classifier, calibrated on unseen brands, gives the probability "
         f"of a 4.0+ rating. About {meta['prevalence']:.0%} of outlets reach it.")
    verdict = ('Good chance 👍' if chance >= .5 else 'Possible, but below even odds 🤔' if chance >= meta['prevalence']
               else 'Unlikely with this profile 👎')
    with st.container(border=True):
        html(f'<p class="tile-v">{chance:.0%} &nbsp;<span style="font-size:18px;font-weight:600">{verdict}</span></p>'
             f'<div class="bar"><div style="width:{chance:.0%}"></div></div>'
             f'<p class="tile-s">Grey track = 100%. City average: {meta["prevalence"]:.0%}. '
             f'Raw model score before calibration: {raw[0]:.0%}.</p>')

    step(3, 'Which group of restaurants is it like?',
         'KMeans clustering places every restaurant in one of 6 segments by cost, cuisines, type and area.')
    if catalog is None:
        st.info('outputs/research/segments.csv is missing.')
        return
    left, right = st.columns([1, 2], gap='large')
    with left:
        with st.container(border=True):
            html(f'<p class="tile-k">Segment {segment}</p>'
                 f'<p class="tile-v">₹{profile["Median cost (₹)"]:,.0f} for two</p>'
                 f'<p class="tile-s">{profile["Outlets"]:,} outlets · mostly {profile["Main type"]} · '
                 f'biggest area {profile["Biggest area"]}</p>')
            chips(profile['Top cuisines'].split(', '))
    with right:
        peers = catalog[catalog['Segment'].eq(segment)]
        nearby = peers[peers['location'].eq(location)]
        st.markdown(f"**Similar restaurants{' in ' + location if len(nearby) else ''}**")
        st.dataframe((nearby if len(nearby) else peers)[['name', 'location', 'cuisines', 'cost']].head(25)
                     .rename(columns={'name': 'Restaurant', 'location': 'Locality', 'cuisines': 'Cuisines',
                                      'cost': 'Cost for two (₹)'}),
                     hide_index=True, width='stretch', height=260)


def market_options():
    cuisines = sorted({tag for tags in catalog['cuisine_tags'] for tag in tags})
    localities = sorted(catalog.loc[catalog['location'].ne(''), 'location'].unique())
    cost_max = max(2000, int(catalog['cost'].max()) if catalog['cost'].notna().any() else 2000)
    return cuisines, localities, cost_max


def pick_cuisine(cuisines, label='Your cuisine', default='north indian', key=None):
    return st.selectbox(label, cuisines, format_func=str.title, key=key,
                        index=cuisines.index(default) if default in cuisines else 0)


def no_directory():
    st.info('Run zomato_ml_project.ipynb to create outputs/research/segments.csv.')


def page_area_finder():
    hero('📍', 'Which area should I open in?',
         'Ranks every Bengaluru area by how many outlets already sell your cuisine in your budget.')
    if catalog is None:
        return no_directory()
    cuisines, _, cost_max = market_options()
    inputs, results = st.columns([3, 2], gap='large')
    with inputs, st.container(border=True):
        html('<p class="card-t">🎯 Select your plan</p>')
        c1, c2 = st.columns(2, gap='large')
        with c1:
            cuisine = pick_cuisine(cuisines)
        with c2:
            criterion = st.selectbox('Recommend areas with', ['Fewest competitors', 'Most competitors',
                                                              'Highest cuisine share'])
        budget = st.slider('Cost for two budget (₹)', 0, cost_max, (300, 1200), step=50)
        minimum = st.slider('Only areas with at least this many outlets', 1, 200, 20, step=5)
    column = 'Cuisine_share_pct' if criterion == 'Highest cuisine share' else 'Cuisine_and_budget'
    summary = locality_summary(catalog, cuisine, budget)
    ranked = summary[summary['Listed_outlets'].ge(minimum)].sort_values(
        [column, 'Listed_outlets', 'Locality'], ascending=[criterion == 'Fewest competitors', False, True])
    with results:
        html('<p class="card-t">⚡ Recommendation</p>')
        if ranked.empty:
            st.info('No area meets this minimum. Lower it to see smaller areas.')
            return
        top = ranked.iloc[0]
        tile('Recommended area', top['Locality'], criterion.lower())
        tile('Competitors there', f"{int(top['Cuisine_and_budget']):,}", f'{cuisine.title()} in your budget')
        tile('Cuisine share', f"{top['Cuisine_share_pct']:.0f}%", f"of {int(top['Listed_outlets']):,} outlets")
    explain('Few competitors can mean an opening, or low demand; many competitors means a proven food hub.',
            'descriptive analytics, not a trained model. Multi-label cuisine matching, then a group-by '
            'aggregation per locality (count, budget filter, median cost, share %) and ranking. '
            'The directory comes from the cleaned data with KMeans segments.')
    title = 'Cuisine share of outlets (%)' if column == 'Cuisine_share_pct' else 'Competitors in your budget'
    st.markdown('**Top 10 areas**')
    hbar(ranked.head(10), column, 'Locality', title, sort=None)
    with st.expander('All areas as a table'):
        st.dataframe(ranked, hide_index=True, width='stretch')


def page_competition():
    hero('⚔️', 'Who will I compete with?',
         'Lists the restaurants in your area that sell the same cuisine at the same price.')
    if catalog is None:
        return no_directory()
    cuisines, localities, cost_max = market_options()
    inputs, results = st.columns([3, 2], gap='large')
    with inputs, st.container(border=True):
        html('<p class="card-t">🎯 Select your plan</p>')
        c1, c2 = st.columns(2, gap='large')
        with c1:
            cuisine = pick_cuisine(cuisines)
        with c2:
            locality = st.selectbox('Area', ['All Bengaluru', *localities],
                                    index=1 + localities.index('BTM') if 'BTM' in localities else 0)
        budget = st.slider('Cost for two budget (₹)', 0, cost_max, (300, 1200), step=50)
    scope = '' if locality == 'All Bengaluru' else locality
    selected = catalog[catalog['location'].eq(scope)] if scope else catalog
    matches = selected[has_cuisine(selected, cuisine)]
    direct = matches[matches['cost'].between(*budget)]
    with results:
        html('<p class="card-t">⚡ Live summary</p>')
        tile('Direct competitors', f'{len(direct):,}', 'same cuisine and budget')
        tile(f'{cuisine.title()} outlets', f'{len(matches):,}', f"{matches['cost'].isna().sum():,} with unknown cost")
        tile('Outlets in area', f'{len(selected):,}', scope or 'all Bengaluru')
    explain(f'Your direct competitors{" in " + scope if scope else ""}: {cuisine.title()}, '
            f'cost for two ₹{budget[0]:,}–₹{budget[1]:,}, cheapest first.',
            'rule-based filtering, not a trained model. Cuisine tags are split into sets (the same '
            'multi-label parsing as the MultiLabelBinarizer features), then filtered by area and a cost range.')
    st.dataframe(direct.sort_values(['cost', 'name'])[['name', 'location', 'cuisines', 'rest_type', 'cost']]
                 .rename(columns={'name': 'Restaurant', 'location': 'Locality', 'cuisines': 'Cuisines',
                                  'rest_type': 'Type', 'cost': 'Cost for two (₹)'}),
                 hide_index=True, width='stretch')


def page_compare():
    hero('⚖️', 'Which of two cuisines is the better bet?',
         'Puts two cuisines side by side: how many outlets sell each, how many fit your budget, the typical price.')
    if catalog is None:
        return no_directory()
    cuisines, localities, cost_max = market_options()
    inputs, results = st.columns([3, 2], gap='large')
    with inputs, st.container(border=True):
        html('<p class="card-t">🎯 Select two cuisines</p>')
        c1, c2 = st.columns(2, gap='large')
        with c1:
            cuisine = pick_cuisine(cuisines, 'First cuisine')
        with c2:
            second = pick_cuisine([c for c in cuisines if c != cuisine], 'Second cuisine', 'chinese')
        c3, c4 = st.columns(2, gap='large')
        locality = c3.selectbox('Area', ['All Bengaluru', *localities])
        budget = c4.slider('Cost for two budget (₹)', 0, cost_max, (300, 1200), step=50)
    scope = '' if locality == 'All Bengaluru' else locality
    selected = catalog[catalog['location'].eq(scope)] if scope else catalog
    comparison = cuisine_comparison(selected, [cuisine, second], budget)
    comparison['Cuisine'] = comparison['Cuisine'].str.title()
    both = int((has_cuisine(selected, cuisine) & has_cuisine(selected, second)).sum())
    with results:
        html('<p class="card-t">⚡ Live comparison</p>')
        for i in range(2):
            cost = comparison['Median cost for two'][i]
            tile(comparison['Cuisine'][i], f"{comparison['Listed outlets'][i]:,} outlets",
                 f"{comparison['In budget'][i]:,} in budget · median "
                 f"{'₹' + format(cost, ',.0f') if pd.notna(cost) else '—'}")
        tile('Serve both', f'{both:,}', 'outlets list both cuisines')
    explain('Fewer outlets in budget means less competition at your price; the median shows the usual price.',
            'comparative descriptive statistics: counts, a budget filter and the median (robust to very '
            'expensive outliers) per cuisine, plus a set intersection for outlets serving both.')
    long = comparison.melt('Cuisine', ['Listed outlets', 'In budget'], 'Measure', 'Outlets')
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X('Outlets:Q'), y=alt.Y('Measure:N', title=None), yOffset=alt.YOffset('Cuisine:N'),
        color=alt.Color('Cuisine:N', scale=alt.Scale(range=[RED, BLUE]), legend=alt.Legend(orient='top', title=None)),
        tooltip=['Cuisine', 'Measure', alt.Tooltip('Outlets:Q', format=',')])
    show(chart, 170)
    st.dataframe(comparison, hide_index=True, width='stretch')


def page_menu():
    hero('📋', 'What should I put on the menu?',
         'Shows the cuisines that are often listed with yours, and the dishes customers like most.')
    if catalog is None:
        return no_directory()
    cuisines, localities, _ = market_options()
    inputs, results = st.columns([3, 2], gap='large')
    with inputs, st.container(border=True):
        html('<p class="card-t">🎯 Select your cuisine</p>')
        c1, c2 = st.columns(2, gap='large')
        with c1:
            cuisine = pick_cuisine(cuisines)
        with c2:
            locality = st.selectbox('Area (optional)', ['All Bengaluru', *localities])
        dishes_on = RAW.exists() and st.toggle('Also look up liked dishes (reads the raw CSV, a few seconds)')
    scope = '' if locality == 'All Bengaluru' else locality
    pairings = cuisine_pairings(catalog, cuisine, scope)
    pairings['Companion cuisine'] = pairings['Companion cuisine'].str.title()
    dishes = read_dishes(RAW, RAW.stat().st_mtime_ns, cuisine, scope) if dishes_on else None
    with results:
        html('<p class="card-t">⚡ Recommendation</p>')
        if pairings.empty:
            tile('Best companion cuisine', '—', 'no pairings for this selection')
        else:
            best = pairings.iloc[0]
            tile('Most common companion', best['Companion cuisine'],
                 f"{best['Share of selected cuisine (%)']:.0f}% of {cuisine.title()} outlets also list it")
            strongest = pairings.sort_values('Lift').iloc[-1]
            tile('Strongest pairing', strongest['Companion cuisine'], f"lift {strongest['Lift']:.1f}× chance")
        if dishes is not None and len(dishes):
            tile('Most-liked dish', dishes.iloc[0]['Dish idea'],
                 f"mentioned by {dishes.iloc[0]['Outlets mentioning dish']:,} outlets")

    st.markdown('#### 🍜 Cuisine pairing')
    explain('Cuisines listed together with yours. Lift above 1 means they go together more than chance.',
            'co-occurrence / market-basket analysis. Lift = P(companion | your cuisine) ÷ P(companion), '
            'the same lift measure the Apriori association rules use on the Cuisine pairings page.')
    if pairings.empty:
        st.info('No cuisine pairings for this selection.')
    else:
        left, right = st.columns([3, 2], gap='large')
        with left:
            hbar(pairings.head(8), 'Lift', 'Companion cuisine', 'Lift (1 = chance)', fmt='.2f')
        with right:
            st.dataframe(pairings, hide_index=True, width='stretch')

    st.markdown('#### 🍛 Dish ideas')
    explain('The dishes customers mention most for this cuisine, from the Zomato "dish_liked" field.',
            'text mining. dish_liked is tokenised into dishes, outlets are de-duplicated by normalised '
            'brand + address, and dish frequency is counted (bag-of-words counting, no trained model).')
    if not RAW.exists():
        st.info('Add data/zomato.csv to see the most-liked dishes.')
    elif dishes is None:
        st.info('Turn on "Also look up liked dishes" above.')
    elif dishes.empty:
        st.info('No dish mentions for this selection.')
    else:
        hbar(dishes, 'Outlets mentioning dish', 'Dish idea', 'Outlets mentioning the dish')


def page_cold_start():
    cold = report('cold_start.csv')
    explain(f'{0 if cold is None else len(cold):,} listed outlets are marked "NEW" and have no rating yet. '
            'The same regression model predicts each one, with a 90% range.')
    if cold is None or cold.empty:
        return st.info('Unrated-outlet predictions appear after training with the full Kaggle CSV.')
    view = cold
    t1, t2, t3 = st.columns(3)
    with t1:
        tile('NEW restaurants', f'{len(cold):,}', 'in the Kaggle data, no rating yet')
    with t2:
        tile('Median prediction', f"{cold['predicted_rating'].median():.2f}",
             f"range {cold['predicted_rating'].min():.2f} – {cold['predicted_rating'].max():.2f}")
    with t3:
        tile('Predicted 4.0+', f"{cold['predicted_rating'].ge(4).sum():,}", 'restaurants')
    left, right = st.columns([2, 3], gap='large')
    with left:
        st.markdown('**Spread of predicted ratings**')
        chart = alt.Chart(view).mark_bar(color=RED, cornerRadiusEnd=4).encode(
            x=alt.X('predicted_rating:Q', bin=alt.Bin(step=0.05), title='Predicted rating'),
            y=alt.Y('count():Q', title='Restaurants'), tooltip=[alt.Tooltip('count():Q', title='Restaurants')])
        show(chart, 420)
    with right:
        st.markdown('**Predictions (highest first) · search with the 🔍 icon on the table**')
        table = view.sort_values('predicted_rating', ascending=False)[
            ['name', 'location', 'predicted_rating', 'lower_90', 'upper_90']].rename(columns={
                'name': 'Restaurant', 'location': 'Area', 'predicted_rating': 'Predicted',
                'lower_90': 'Low (90%)', 'upper_90': 'High (90%)'})
        st.dataframe(table, hide_index=True, width='stretch', height=420,
                     column_config={c: st.column_config.NumberColumn(format='%.2f')
                                    for c in ('Predicted', 'Low (90%)', 'High (90%)')})
    st.download_button('⬇️ Download all predictions (CSV)', view.to_csv(index=False), 'cold_start.csv', 'text/csv')


def page_models():
    hero('📊', 'How accurate are the models?',
         'Every score is measured on restaurant brands the models never saw, so it reflects a truly new restaurant.')
    cv, heldout = report('cv.csv'), report('heldout.csv')
    if cv is None or heldout is None:
        return st.info('Run zomato_ml_project.ipynb to create the reports.')
    final = dict(zip(heldout['Metric'], heldout['Value']))
    regression, classification, shap_tab, reviews_tab = st.tabs(
        ['📈 Regression', '✅ Classification', '🔍 What drives the rating', '💬 Review text'])

    with regression:
        explain('Compares the rating models by error (RMSE, lower is better) across repeated brand-grouped '
                'cross-validation, then shows the final test score of the chosen model.')
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            tile('Test RMSE', f"{final['RMSE']:.3f}", 'rating points')
        with t2:
            tile('Test MAE', f"{final['MAE']:.3f}", 'average miss')
        with t3:
            tile('Test R²', f"{final['R²']:.3f}", 'variance explained')
        with t4:
            tile('90% range coverage', f"{final['90% interval outlet coverage']:.0%}", 'of test outlets')
        rows = cv[cv['Task'].eq('Regression') & cv['Metric'].eq('RMSE')]
        st.markdown('**Cross-validation RMSE (bar = mean, line = ± 1 SD)**')
        error_bars(rows, 'RMSE', 'RMSE (lower is better)', RED)

    with classification:
        explain('Compares the 4.0+ classifiers by average precision (AP, higher is better) and checks that '
                'the calibrated probabilities match reality.')
        t1, t2, t3 = st.columns(3)
        with t1:
            tile('Test AP', f"{final['AP']:.3f}", f"baseline ≈ {meta.get('prevalence', 0.2):.2f}")
        with t2:
            tile('Test ROC AUC', f"{final['ROC AUC']:.3f}", '0.5 = coin flip')
        with t3:
            tile('Test Brier', f"{final['Brier']:.3f}", f"{final['Brier before calibration']:.3f} before calibration")
        rows = cv[cv['Task'].eq('Classification') & cv['Metric'].eq('AP')]
        st.markdown('**Cross-validation AP (bar = mean, line = ± 1 SD)**')
        error_bars(rows, 'AP', 'Average precision (higher is better)', BLUE)
        if (OUT / 'classification.png').exists():
            st.markdown('**Precision–recall curve and probability calibration on the test brands**')
            st.image(str(OUT / 'classification.png'), width='stretch')

    with shap_tab:
        explain('SHAP shows which inputs move the predicted rating the most, in rating points on average.')
        shap = report('shap_importance.csv')
        if shap is not None:
            data = shap.head(15).rename(columns={'feature': 'Feature', 'mean_abs_shap': 'Impact'})
            hbar(data, 'Impact', 'Feature', 'Average impact on the rating (points)', fmt='.3f')

    with reviews_tab:
        explain('After opening, customer reviews exist. This experiment measures how much better the rating '
                'is predicted from review text (TF-IDF) than from the profile alone.')
        reviews = report('review_experiment.csv')
        if reviews is None:
            st.info('The review experiment runs only with the full Kaggle CSV.')
        else:
            hbar(reviews.rename(columns={'R²': 'R2'}), 'R2', 'Model', 'Test R² (higher is better)', fmt='.3f')
            st.dataframe(reviews.drop(columns='Best parameters', errors='ignore'), hide_index=True, width='stretch')


def page_segments():
    hero('🧩', 'What kinds of restaurants exist in Bengaluru?',
         'Clustering groups every outlet into 6 segments by cost, cuisines, type and area — '
         'pick a segment to see who is in it.')
    if catalog is None:
        return st.info('Run zomato_ml_project.ipynb to create outputs/research/segments.csv.')
    profiles = segment_profiles(catalog)
    inputs, results = st.columns([3, 2], gap='large')
    with inputs, st.container(border=True):
        html('<p class="card-t">🧩 Select a segment</p>')
        segment = st.pills('Segment', list(profiles.index), default=list(profiles.index)[0],
                           format_func=lambda s: f'Segment {s}', required=True, label_visibility='collapsed')
        profile = profiles.loc[segment]
        st.markdown('**Top cuisines in this segment**')
        chips(profile['Top cuisines'].split(', '))
    with results:
        html('<p class="card-t">⚡ Segment summary</p>')
        tile(f'Segment {segment}', f"{profile['Outlets']:,} outlets", f"{profile['Outlets'] / len(catalog):.0%} of all")
        tile('Typical cost', f"₹{profile['Median cost (₹)']:,.0f}", 'median for two')
        tile('Mostly', profile['Main type'], f"biggest area {profile['Biggest area']}")

    left, right = st.columns(2, gap='large')
    data = profiles.reset_index().assign(Segment=lambda d: 'Segment ' + d['Segment'].astype(str))
    with left:
        st.markdown('**Outlets per segment**')
        hbar(data, 'Outlets', 'Segment', 'Outlets', sort=None)
    with right:
        st.markdown('**Typical cost per segment**')
        hbar(data, 'Median cost (₹)', 'Segment', 'Median cost for two (₹)', sort=None)
    st.markdown(f'**Restaurants in segment {segment}**')
    st.dataframe(catalog[catalog['Segment'].eq(segment)][['name', 'location', 'cuisines', 'rest_type', 'cost']]
                 .head(200).rename(columns={'name': 'Restaurant', 'location': 'Locality', 'cuisines': 'Cuisines',
                                            'rest_type': 'Type', 'cost': 'Cost for two (₹)'}),
                 hide_index=True, width='stretch')
    clustering = report('clustering.csv')
    if clustering is not None:
        with st.expander('Why KMeans? Comparison with GMM and HDBSCAN'):
            st.caption('Silhouette: higher is better. Davies–Bouldin: lower is better. ARI: stability on '
                       'resampled data (1 = identical). HDBSCAN leaves some outlets unassigned.')
            st.dataframe(clustering.groupby('Algorithm').mean(numeric_only=True).drop(columns='Run').round(3),
                         width='stretch')


def page_rules():
    hero('🔗', 'Which cuisines go together?',
         'Apriori association rules find cuisine pairs listed together more often than chance (lift above 1).')
    rules = read_csv(ROOT / 'outputs/association_rules.csv',
                     (ROOT / 'outputs/association_rules.csv').stat().st_mtime_ns) \
        if (ROOT / 'outputs/association_rules.csv').exists() else None
    if rules is None:
        return st.info('outputs/association_rules.csv is missing.')
    inputs, results = st.columns([3, 2], gap='large')
    with inputs, st.container(border=True):
        html('<p class="card-t">🔗 Select a cuisine</p>')
        pick = st.selectbox('Cuisine', ['Any cuisine'] + sorted(
            {part.strip() for rule in rules['rule'] for part in rule.split('→')}))
        min_lift = st.slider('Minimum lift', 1.0, float(np.ceil(rules['lift'].max())), 1.0, step=0.5)
    view = rules[rules['lift'].ge(min_lift)]
    if pick != 'Any cuisine':
        view = view[view['rule'].str.contains(pick, regex=False)]
    with results:
        html('<p class="card-t">⚡ Live summary</p>')
        tile('Rules found', f'{len(view):,}', f'of {len(rules):,}')
        tile('Strongest pair', view.sort_values('lift').iloc[-1]['rule'] if len(view) else '—',
             f"lift {view['lift'].max():.1f}" if len(view) else '')
    explain('Rules like "Street Food → Mithai": restaurants listing the left cuisine often list the right one too.',
            'Apriori association-rule mining (market-basket analysis, unsupervised). Each restaurant is a '
            '"basket" of cuisines; frequent itemsets above a minimum support become rules, ranked by lift.')
    left, right = st.columns([3, 2], gap='large')
    with left:
        if len(view):
            hbar(view.nlargest(12, 'lift'), 'lift', 'rule', 'Lift (1 = chance)', fmt='.2f')
        st.caption('Support = share of restaurants with the pair · Confidence = P(right | left) · '
                   'Lift > 1 = together more than chance.')
    with right:
        st.dataframe(view, hide_index=True, width='stretch')
    if (ROOT / 'outputs/assoc_network.png').exists():
        with st.expander('Network of cuisine rules'):
            st.image(str(ROOT / 'outputs/assoc_network.png'), width='stretch')


st.logo(str(ROOT / 'assets/logo.svg'), size='large')
st.navigation({
    'Rating prediction': [
        st.Page(page_rating, title='Predict a rating', icon='🔮', default=True),
    ],
    'Market Explorer': [
        st.Page(page_area_finder, title='Best area finder', icon='📍', url_path='area-finder'),
        st.Page(page_competition, title='Competition check', icon='⚔️', url_path='competition'),
    ],
    'Menu Planner': [
        st.Page(page_compare, title='Compare cuisines', icon='⚖️', url_path='compare'),
        st.Page(page_menu, title='Menu ideas', icon='📋', url_path='menu'),
        st.Page(page_rules, title='Cuisine pairings (Apriori)', icon='🔗', url_path='pairings'),
    ],
    'Insights': [
        st.Page(page_models, title='Model performance', icon='📊', url_path='models'),
        st.Page(page_segments, title='Segments', icon='🧩', url_path='segments'),
    ],
}, position='sidebar', expanded=True).run()
if artifacts:
    st.caption(f"Model: {meta['source']} · {meta['rated']:,} rated outlets · "
               f"{meta['regressor']} regressor · {meta['classifier']}")
