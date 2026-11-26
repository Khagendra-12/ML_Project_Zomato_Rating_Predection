"""Bengaluru directory comparisons and menu ideas for Streamlit and the notebook."""
from pathlib import Path

import pandas as pd

from research_features import labels
from utils import normalize_brand

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / 'outputs/research/segments.csv'
RAW = ROOT / 'data/zomato.csv'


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


def render_market_explorer():
    import streamlit as st

    if not CATALOG.exists():
        st.info('Generate the restaurant directory with python train_research.py to open this explorer.')
        return
    catalog = cached_catalog(st)
    cuisines = sorted({tag for tags in catalog['cuisine_tags'] for tag in tags})
    localities = sorted(catalog.loc[catalog['location'].ne(''), 'location'].unique())
    if not cuisines or not localities:
        st.info('This directory needs cuisine and locality records for market comparisons.')
        return

    st.subheader('Bengaluru Market Explorer')
    st.caption('Based on the saved Zomato directory. Outlet counts reflect historical listings. '
               'Demand, profitability, and current operating status require separate data.')
    controls = st.columns(3)
    with controls[0]:
        cuisine = st.selectbox('Primary cuisine', cuisines,
                               index=cuisines.index('north indian') if 'north indian' in cuisines else 0,
                               format_func=str.title)
    with controls[1]:
        locality = st.selectbox('Focus locality', ['All Bengaluru localities', *localities])
    scope = '' if locality == 'All Bengaluru localities' else locality
    with controls[2]:
        cost_max = max(2000, int(catalog['cost'].max()) if catalog['cost'].notna().any() else 2000)
        budget = st.slider('Cost for two budget (₹)', 0, cost_max, (300, 1200), step=50)

    finder, competition, compare, menu = st.tabs(
        ['Best Area Finder', 'Competition Check', 'Compare Cuisines', 'Menu Ideas'])

    with finder:
        st.caption('Rank localities for your selected cuisine and budget. Low competition measures '
                   'listed supply and can also occur where demand is low.')
        summary = locality_summary(catalog, cuisine, budget)
        minimum = st.number_input('Minimum listed outlets per locality', min_value=1, value=20, step=5)
        criterion = st.selectbox('Rank areas by', [
            'Fewest cuisine-and-budget competitors', 'Most cuisine-and-budget peers',
            'Highest cuisine share'])
        column = {'Fewest cuisine-and-budget competitors': 'Cuisine_and_budget',
                  'Most cuisine-and-budget peers': 'Cuisine_and_budget',
                  'Highest cuisine share': 'Cuisine_share_pct'}[criterion]
        candidates = summary[summary['Listed_outlets'].ge(minimum)].sort_values(
            [column, 'Listed_outlets', 'Locality'],
            ascending=[criterion.startswith('Fewest'), False, True])
        if candidates.empty:
            st.info('No locality meets this minimum. Lower it to explore smaller areas.')
        else:
            st.metric('Top locality for this criterion', candidates.iloc[0]['Locality'])
            st.bar_chart(candidates.head(10).set_index('Locality')[column])
            st.dataframe(candidates, hide_index=True, width='stretch')
        st.caption('Missing costs are excluded from budget matches. Ranking compares all known localities.')

    selected = catalog[catalog['location'].eq(scope)] if scope else catalog
    with competition:
        matches = selected[has_cuisine(selected, cuisine)]
        direct = matches[matches['cost'].between(*budget)]
        unknown = matches['cost'].isna().sum()
        for widget, (label, value) in zip(st.columns(3), [
                ('Listed outlets', len(selected)), ('Cuisine matches', len(matches)),
                ('Cuisine and budget matches', len(direct))]):
            widget.metric(label, f'{value:,}')
        st.caption(f'{unknown:,} matching outlets have unknown cost. The table shows listings '
                   'in the selected cuisine and budget range.')
        columns = ['name', 'location', 'cuisines', 'rest_type', 'cost']
        st.dataframe(direct.sort_values(['cost', 'name'])[columns], hide_index=True, width='stretch')

    with compare:
        alternatives = [value for value in cuisines if value != cuisine]
        if alternatives:
            second = st.selectbox('Compare against', alternatives, format_func=str.title)
            comparison = cuisine_comparison(selected, [cuisine, second], budget)
            comparison['Cuisine'] = comparison['Cuisine'].str.title()
            st.dataframe(comparison, hide_index=True, width='stretch')
            st.bar_chart(comparison.set_index('Cuisine')[['Listed outlets', 'In budget']])
            overlap = int((has_cuisine(selected, cuisine) & has_cuisine(selected, second)).sum())
            st.metric('Outlets listing both cuisines', overlap)
        else:
            st.info('Two distinct cuisines are needed for a comparison.')

    with menu:
        st.markdown('#### Cuisine pairings')
        st.caption('Co-listings indicate which cuisines appear together. Lift above 1 indicates '
                   'more co-occurrence than expected from citywide frequencies.')
        pairings = cuisine_pairings(catalog, cuisine, scope)
        if pairings.empty:
            st.info('There are no cuisine pairings for this selection.')
        else:
            st.dataframe(pairings, hide_index=True, width='stretch')
        st.markdown('#### Dish ideas from Zomato listings')
        if RAW.exists():
            st.caption('Counts reflect outlets whose dish_liked field mentions the dish. '
                       'A dish may belong to any cuisine on a multi-cuisine listing.')
            if st.toggle('Look up dish mentions'):
                results = cached_dishes(st, cuisine, scope)
                if results.empty:
                    st.info('No dish mentions were found for this selection.')
                else:
                    st.dataframe(results, hide_index=True, width='stretch')
        else:
            st.info('Add data/zomato.csv to look up dish-level ideas. Cuisine pairings work with the saved directory.')


def cached_catalog(st):
    return st.cache_data(_read_snapshot)(CATALOG, CATALOG.stat().st_mtime_ns)


def _read_snapshot(path, modified_ns):
    return read_catalog(path)


def cached_dishes(st, cuisine, scope):
    return st.cache_data(_read_dishes)(RAW, RAW.stat().st_mtime_ns, cuisine, scope)


def _read_dishes(path, modified_ns, cuisine, scope):
    return dish_mentions(path, cuisine, scope)
