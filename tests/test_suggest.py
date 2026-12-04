import numpy as np
import pandas as pd
import plotly.express as px
import pytest

from data_visualizer.load import clean
from data_visualizer.profile import profile
from data_visualizer.render import figure
from data_visualizer.spec import WEEKDAY_HOUR, Kind
from data_visualizer.suggest import default_agg, pick_grain, suggest


def specs(df):
    df = clean(df)
    return suggest(df, profile(df))


def kinds(df):
    return [s.kind for s in specs(df)]


def test_dates_and_a_number_give_a_line():
    df = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=60), "sales": range(60)})
    line = specs(df)[0]
    assert (line.kind, line.x, line.y, line.agg, line.grain) == (
        Kind.LINE,
        "day",
        ("sales",),
        "sum",
        "D",
    )


def test_timestamps_with_hours_give_a_weekday_hour_heatmap():
    df = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=500, freq="h"), "trips": 1})
    heat = next(s for s in specs(df) if s.kind == Kind.HEATMAP)
    assert heat.grain == WEEKDAY_HOUR
    surface = next(s for s in specs(df) if s.kind == Kind.SURFACE)
    assert surface.grain == WEEKDAY_HOUR


def test_category_and_number_give_a_capped_bar():
    bar = next(s for s in specs(px.data.tips()) if s.kind == Kind.BAR)
    assert bar.top == 15


def test_shares_only_for_totals_and_few_groups():
    df = pd.DataFrame({"k": list("abc") * 10, "avg_score": np.linspace(1, 5, 30)})
    assert Kind.DONUT not in kinds(df)
    df = pd.DataFrame({"k": list("abc") * 10, "sales": range(30)})
    assert Kind.DONUT in kinds(df)
    df = pd.DataFrame({"k": [f"c{i}" for i in range(30)] * 2, "sales": range(60)})
    assert Kind.DONUT not in kinds(df)


def test_strongly_related_numbers_lead_with_a_scatter():
    iris = specs(px.data.iris())
    assert iris[0].kind == Kind.SCATTER
    assert {iris[0].x, iris[0].y[0]} == {"petal_length", "petal_width"}


def test_weakly_related_numbers_get_no_scatter():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    assert Kind.SCATTER not in kinds(df)


def test_relabelled_categories_are_not_charted_twice():
    assert all("species_id" not in s.columns for s in specs(px.data.iris()))


def test_maps():
    assert specs(px.data.carshare())[0].kind == Kind.MAP
    gap = specs(px.data.gapminder())
    assert gap[0].kind == Kind.CHOROPLETH


def test_panel_data_uses_the_latest_year_instead_of_adding_up_years():
    for spec in specs(px.data.gapminder()):
        if spec.kind in (Kind.BAR, Kind.CHOROPLETH, Kind.TREEMAP):
            assert spec.filters == (("year", "year", 2007),)


def test_wide_tables_compare_columns_on_one_line():
    line = specs(px.data.stocks())[0]
    assert line.kind == Kind.LINE and len(line.y) == 6


def test_compass_directions_go_on_a_polar_chart():
    assert specs(px.data.wind())[0].kind == Kind.POLAR


def test_variety_and_limit():
    out = specs(px.data.tips())
    assert len(out) <= 8
    assert max([s.kind for s in out].count(k) for k in Kind) <= 2


def test_constant_empty_and_text_columns_are_ignored():
    df = pd.DataFrame(
        {
            "same": ["x"] * 50,
            "blank": [None] * 50,
            "note": [f"free text number {i} goes here and on" for i in range(50)],
            "v": range(50),
            "k": list("ab") * 25,
        }
    )
    used = set().union(*(s.columns for s in specs(df)))
    assert used <= {"v", "k"}


def test_a_single_column_still_gets_a_chart():
    assert specs(pd.DataFrame({"v": np.arange(100.0)}))[0].kind == Kind.HISTOGRAM
    assert specs(pd.DataFrame({"k": list("abcab")}))[0].kind == Kind.BAR


@pytest.mark.parametrize("name", ["gapminder", "tips", "iris", "stocks", "carshare", "wind"])
def test_every_suggestion_draws(name):
    df = clean(getattr(px.data, name)())
    for spec in suggest(df, profile(df)):
        assert figure(df, spec).data, spec


def test_helpers():
    assert default_agg("total_sales") == "sum"
    assert default_agg("lifeExp") == "mean"
    hourly = pd.Series(pd.date_range("2024-01-01", periods=200, freq="h"))
    assert pick_grain(hourly, True) == "h"
    assert pick_grain(pd.Series(pd.date_range("2000-01-01", periods=5000)), False) == "W"
    orders = pd.Series(pd.date_range("2024-01-01", periods=700).repeat(2))
    assert pick_grain(orders, False) == "W"
