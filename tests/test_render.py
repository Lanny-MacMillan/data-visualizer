import numpy as np
import pandas as pd
import plotly.express as px
import pytest

from data_visualizer.render import build, figure, title_for
from data_visualizer.spec import SAMPLE_ROWS, WEEKDAY_HOUR, ChartSpec, Kind


@pytest.fixture
def tips():
    return px.data.tips()


def test_bar_of_means_is_not_summed(tips):
    chart = build(tips, ChartSpec(Kind.BAR, x="day", y=("tip",), agg="mean"))
    got = chart.data.set_index("day")["tip"]
    assert got.to_dict() == pytest.approx(tips.groupby("day")["tip"].mean().to_dict())
    assert chart.kwargs["orientation"] == "h"
    assert list(got) == sorted(got, reverse=True)


def test_many_categories_become_top_n_plus_other():
    df = pd.DataFrame({"item": [f"i{n}" for n in range(5000)], "v": np.arange(5000)})
    chart = build(df, ChartSpec(Kind.BAR, x="item", y=("v",), agg="sum", top=15))
    assert len(chart.data) == 16
    assert chart.data["item"].iloc[-1] == "Other"
    assert chart.data["v"].sum() == df["v"].sum()


def test_other_uses_the_right_aggregate_for_means():
    df = pd.DataFrame({"k": list("abcd"), "v": [10.0, 8, 2, 4]})
    chart = build(df, ChartSpec(Kind.BAR, x="k", y=("v",), agg="mean", top=2))
    assert chart.data.set_index("k")["v"].to_dict() == {"a": 10, "b": 8, "Other": 3}


def test_donut_never_has_more_than_six_slices():
    df = pd.DataFrame({"k": [f"c{n % 40}" for n in range(400)]})
    chart = build(df, ChartSpec(Kind.DONUT, x="k"))
    assert len(chart.data) <= 6


def test_line_rolls_up_to_the_grain():
    df = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=90), "n": 1})
    chart = build(df, ChartSpec(Kind.LINE, x="when", y=("n",), agg="sum", grain="M"))
    assert chart.data["n"].tolist() == [31, 29, 30]


def test_line_with_several_measures_is_wide(tips):
    stocks = px.data.stocks().assign(date=lambda d: pd.to_datetime(d["date"]))
    chart = build(stocks, ChartSpec(Kind.LINE, x="date", y=("GOOG", "AAPL")))
    assert chart.kwargs["y"] == ["GOOG", "AAPL"]
    assert len(chart.data) == len(stocks)


def test_scatter_is_sampled_when_large():
    n = SAMPLE_ROWS + 10
    df = pd.DataFrame({"a": np.arange(n), "b": np.arange(n)})
    chart = build(df, ChartSpec(Kind.SCATTER, x="a", y=("b",)))
    assert chart.sampled and len(chart.data) == SAMPLE_ROWS


def test_filters(tips):
    chart = build(tips, ChartSpec(Kind.BAR, x="day", filters=(("smoker", "==", "Yes"),)))
    assert chart.data["count"].sum() == (tips["smoker"] == "Yes").sum()


def test_year_filter_on_dates_and_on_year_numbers():
    df = pd.DataFrame({"when": pd.to_datetime(["2023-05-01", "2024-05-01"]), "k": ["a", "b"]})
    chart = build(df, ChartSpec(Kind.BAR, x="k", filters=(("when", "year", 2024),)))
    assert chart.data["k"].tolist() == ["b"]
    gap = px.data.gapminder()
    chart = build(gap, ChartSpec(Kind.BAR, x="continent", filters=(("year", "year", 2007),)))
    assert chart.data["count"].sum() == 142


def test_weekday_hour_heatmap():
    df = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=24 * 14, freq="h"), "n": 1})
    chart = build(df, ChartSpec(Kind.HEATMAP, x="t", y=("n",), agg="sum", grain=WEEKDAY_HOUR))
    assert chart.data.shape == (7, 24)
    assert chart.data.index[0] == "Monday"
    assert (chart.data == 2).all().all()


def test_rows_with_missing_values_in_used_columns_are_dropped():
    df = pd.DataFrame({"k": ["a", None, "b"], "v": [1.0, 2.0, None]})
    chart = build(df, ChartSpec(Kind.BAR, x="k", y=("v",), agg="sum"))
    assert chart.data["k"].tolist() == ["a"]


@pytest.mark.parametrize(
    "spec",
    [
        ChartSpec(Kind.BAR, x="day", y=("tip",), agg="mean"),
        ChartSpec(Kind.BAR, x="size"),
        ChartSpec(Kind.LINE, x="size", y=("tip",), agg="mean"),
        ChartSpec(Kind.SCATTER, x="total_bill", y=("tip",), color="time", size="size"),
        ChartSpec(Kind.SCATTER3D, x="total_bill", y=("tip",), z="size", color="day"),
        ChartSpec(Kind.HISTOGRAM, x="tip", color="sex"),
        ChartSpec(Kind.BOX, x="day", y=("tip",)),
        ChartSpec(Kind.VIOLIN, x="day", y=("tip",)),
        ChartSpec(Kind.HEATMAP, dims=("day", "time")),
        ChartSpec(Kind.HEATMAP, dims=("day", "time"), y=("tip",), agg="mean"),
        ChartSpec(Kind.CORR, dims=("total_bill", "tip", "size")),
        ChartSpec(Kind.TREEMAP, dims=("day", "time"), y=("total_bill",), agg="sum"),
        ChartSpec(Kind.SUNBURST, dims=("sex", "smoker")),
        ChartSpec(Kind.DONUT, x="day", y=("tip",), agg="sum"),
        ChartSpec(Kind.POLAR, x="day", y=("tip",), agg="sum", color="sex"),
    ],
    ids=lambda s: s.kind.value,
)
def test_every_kind_draws(tips, spec):
    fig = figure(tips, spec)
    assert fig.data
    assert title_for(spec)


def test_maps():
    car = px.data.carshare()
    fig = figure(car, ChartSpec(Kind.MAP, dims=("centroid_lat", "centroid_lon"), color="car_hours"))
    assert fig.data[0].type == "scattermap"
    gap = px.data.gapminder()
    for x in ("iso_alpha", "country"):
        spec = ChartSpec(
            Kind.CHOROPLETH, x=x, y=("pop",), agg="sum", filters=(("year", "year", 2007),)
        )
        chart = build(gap, spec)
        assert chart.kwargs["locationmode"] == ("ISO-3" if x == "iso_alpha" else "country names")
        assert figure(gap, spec).data
