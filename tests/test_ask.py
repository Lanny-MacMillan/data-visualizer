import numpy as np
import pandas as pd
import plotly.express as px
import pytest

from data_visualizer.ask import ask, examples
from data_visualizer.load import clean
from data_visualizer.profile import profile
from data_visualizer.render import figure
from data_visualizer.spec import WEEKDAY_HOUR, Kind


def load(name):
    if name == "taxi":
        t = pd.date_range("2025-01-01", periods=24 * 60, freq="h")
        trips = np.random.default_rng(0).integers(50, 500, len(t))
        df = pd.DataFrame(
            {"hour_start": t, "trips": trips, "borough": ["Manhattan", "Queens"] * 720}
        )
    else:
        df = getattr(px.data, name)()
    return clean(df)


DATA = {n: load(n) for n in ["tips", "gapminder", "stocks", "iris", "carshare", "wind", "taxi"]}
PROFILES = {n: profile(df) for n, df in DATA.items()}


def run(name, text):
    return ask(text, DATA[name], PROFILES[name])


# (dataset, request, expected spec fields)
CASES = [
    ("tips", "average tip by day", dict(kind=Kind.BAR, x="day", y=("tip",), agg="mean")),
    ("tips", "avg tip per day", dict(kind=Kind.BAR, x="day", y=("tip",), agg="mean")),
    ("tips", "mean tips for each day", dict(kind=Kind.BAR, x="day", y=("tip",), agg="mean")),
    ("tips", "total bill by time", dict(kind=Kind.BAR, x="time", y=("total_bill",), agg="sum")),
    ("tips", "sum of tip by sex", dict(kind=Kind.BAR, x="sex", y=("tip",), agg="sum")),
    ("tips", "median total bill by day", dict(x="day", y=("total_bill",), agg="median")),
    ("tips", "highest tip by day", dict(x="day", y=("tip",), agg="max")),
    ("tips", "how many tables by day", dict(kind=Kind.BAR, x="day", y=(), agg=None)),
    ("tips", "count by smoker", dict(kind=Kind.BAR, x="smoker", y=())),
    ("tips", "tip vs total bill", dict(kind=Kind.SCATTER, x="total_bill", y=("tip",))),
    ("tips", "tip against total_bill", dict(kind=Kind.SCATTER, x="total_bill", y=("tip",))),
    (
        "tips",
        "relationship between total bill and tip",
        dict(kind=Kind.SCATTER, x="total_bill", y=("tip",)),
    ),
    ("tips", "tip vs total bill colored by smoker", dict(kind=Kind.SCATTER, color="smoker")),
    ("tips", "tip vs total bill by time", dict(kind=Kind.SCATTER, color="time")),
    ("tips", "distribution of tip", dict(kind=Kind.HISTOGRAM, x="tip")),
    ("tips", "histogram of total bill", dict(kind=Kind.HISTOGRAM, x="total_bill")),
    ("tips", "tip distribution by day", dict(kind=Kind.BOX, x="day", y=("tip",))),
    ("tips", "box plot of tip by sex", dict(kind=Kind.BOX, x="sex", y=("tip",))),
    ("tips", "violin of tip by day", dict(kind=Kind.VIOLIN, x="day", y=("tip",))),
    ("tips", "share of total bill by day", dict(kind=Kind.DONUT, x="day", y=("total_bill",))),
    ("tips", "pie of day", dict(kind=Kind.DONUT, x="day")),
    ("tips", "average tip by day and time", dict(kind=Kind.BAR, x="day", color="time")),
    ("tips", "heatmap of day and time", dict(kind=Kind.HEATMAP, dims=("day", "time"))),
    ("tips", "tip on sunday", dict(filters=(("day", "==", "Sun"),))),
    ("tips", "average tip by day for smokers", dict(x="day", filters=(("smoker", "==", "Yes"),))),
    ("tips", "average tip by day where time is dinner", dict(filters=(("time", "==", "Dinner"),))),
    ("tips", "3d tip total bill size", dict(kind=Kind.SCATTER3D)),
    ("tips", "correlation", dict(kind=Kind.CORR)),
    ("tips", "bill by day", dict(kind=Kind.BAR, x="day", y=("total_bill",))),
    ("tips", "averge tip by dya", dict(kind=Kind.BAR, x="day", y=("tip",), agg="mean")),
    ("tips", "tips by gender", dict(kind=Kind.BAR, x="sex", y=("tip",))),
    ("tips", "smokers vs non smokers tip", dict(kind=Kind.BAR, x="smoker", y=("tip",))),
    ("tips", "dinner vs lunch total bill", dict(kind=Kind.BAR, x="time", y=("total_bill",))),
    (
        "tips",
        "dinner vs lunch on sat and sun",
        dict(x="time", filters=(("day", "in", ("Sat", "Sun")),)),
    ),
    ("tips", "average tip by size", dict(kind=Kind.BAR, x="size", agg="mean")),
    ("tips", "tip by day as a line", dict(kind=Kind.LINE, x="day")),
    ("gapminder", "life expectancy over time", dict(kind=Kind.LINE, x="year", y=("lifeExp",))),
    ("gapminder", "lifeExp by year by continent", dict(kind=Kind.LINE, color="continent")),
    (
        "gapminder",
        "top 10 countries by population in 2007",
        dict(
            kind=Kind.BAR,
            x="country",
            y=("pop",),
            top=10,
            others=False,
            filters=(("year", "year", 2007),),
        ),
    ),
    (
        "gapminder",
        "gdp per capita vs life expectancy",
        dict(kind=Kind.SCATTER, x="lifeExp", y=("gdpPercap",)),
    ),
    (
        "gapminder",
        "relationship between gdp per capita and life expectancy",
        dict(kind=Kind.SCATTER, x="gdpPercap", y=("lifeExp",)),
    ),
    ("gapminder", "map of life expectancy", dict(kind=Kind.CHOROPLETH, y=("lifeExp",))),
    ("gapminder", "population by continent and country", dict(kind=Kind.TREEMAP)),
    ("gapminder", "treemap of population", dict(kind=Kind.TREEMAP, dims=("continent", "country"))),
    ("gapminder", "bottom 5 countries by life expectancy", dict(top=-5, others=False)),
    (
        "gapminder",
        "life expectancy in China",
        dict(kind=Kind.LINE, x="year", filters=(("country", "==", "China"),)),
    ),
    ("gapminder", "lifeexp vs gdp colored by continent", dict(x="gdpPercap", color="continent")),
    (
        "gapminder",
        "average lifeExp in Asia over time",
        dict(filters=(("continent", "==", "Asia"),)),
    ),
    ("stocks", "GOOG and AAPL over time", dict(kind=Kind.LINE, y=("GOOG", "AAPL"))),
    ("stocks", "goog trend", dict(kind=Kind.LINE, x="date", y=("GOOG",))),
    ("stocks", "AMZN by month", dict(kind=Kind.LINE, grain="M")),
    ("iris", "petal length vs petal width by species", dict(kind=Kind.SCATTER, color="species")),
    ("iris", "average sepal width by species", dict(kind=Kind.BAR, x="species")),
    ("carshare", "map", dict(kind=Kind.MAP)),
    ("carshare", "car hours on a map", dict(kind=Kind.MAP, color="car_hours")),
    ("wind", "frequency by direction", dict(kind=Kind.POLAR, x="direction")),
    ("taxi", "trips by weekday and hour", dict(kind=Kind.HEATMAP, grain=WEEKDAY_HOUR)),
    (
        "taxi",
        "trips by weekday and hour in 3d",
        dict(kind=Kind.SURFACE, grain=WEEKDAY_HOUR),
    ),
    ("tips", "surface of tip by day and time", dict(kind=Kind.SURFACE, dims=("day", "time"))),
    ("taxi", "trips per day", dict(kind=Kind.LINE, grain="D", agg="sum")),
    ("taxi", "trips in Queens by week", dict(grain="W", filters=(("borough", "==", "Queens"),))),
    ("taxi", "total trips by borough", dict(kind=Kind.BAR, x="borough", agg="sum")),
]


@pytest.mark.parametrize(("name", "text", "want"), CASES, ids=[c[1] for c in CASES])
def test_requests(name, text, want):
    answer = run(name, text)
    assert answer.spec is not None, answer.message
    got = {k: getattr(answer.spec, k) for k in want}
    assert got == want, answer.read_as
    assert figure(DATA[name], answer.spec).data


def test_read_as_explains_the_interpretation():
    answer = run("tips", "average tip by day")
    assert answer.read_as == "Average tip, grouped by day, as a bar chart"


def test_unknown_words_are_reported():
    answer = run("tips", "average tip by day please thanks")
    assert {"please", "thanks"} <= set(answer.ignored)


def test_no_matching_column_gives_a_helpful_message():
    answer = run("tips", "show me sales by region")
    assert answer.spec is None
    assert "tip" in answer.message
    assert answer.suggestions


def test_empty_request():
    answer = run("tips", "   ")
    assert answer.spec is None and answer.message


def test_alternatives_are_other_ways_to_draw_it():
    answer = run("tips", "average tip by day")
    kinds = [a.kind for a in answer.alternatives]
    assert Kind.BAR not in kinds
    assert {Kind.BOX, Kind.DONUT} & set(kinds) or Kind.LINE in kinds
    for alt in answer.alternatives:
        assert figure(DATA["tips"], alt).data


def test_examples_work_for_every_dataset():
    for name, df in DATA.items():
        found = examples(df, PROFILES[name])
        assert 3 <= len(found) <= 6, name
        for text in found:
            assert run(name, text).spec is not None, (name, text)
