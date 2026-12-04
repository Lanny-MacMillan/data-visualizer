import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pytest

from data_visualizer import codegen
from data_visualizer.render import build, surface
from data_visualizer.spec import ChartSpec, Kind
from tests.specs import TIPS_SPECS

ARRAYS = ["x", "y", "z", "values", "labels", "r", "theta", "lat", "lon", "locations", "ids"]


def run_code(code: str, df: pd.DataFrame) -> go.Figure:
    shown = []
    namespace = {"df": df}
    exec(code.replace("fig.show()", "shown.append(fig)"), {"shown": shown, **namespace})
    return shown[0]


def arrays(fig: go.Figure) -> list[dict]:
    traces = json.loads(fig.to_json())["data"]
    return [{k: t[k] for k in ARRAYS if k in t} for t in traces]


def expected(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    chart = build(df, spec)
    if chart.func == "surface":
        return surface(chart.data, **chart.kwargs)
    return getattr(px, chart.func)(chart.data, **chart.kwargs)


def assert_same_chart(df, spec):
    code = codegen.to_code(df, spec)
    assert arrays(run_code(code, df)) == arrays(expected(df, spec)), code


@pytest.mark.parametrize("spec", TIPS_SPECS, ids=lambda s: s.kind.value)
def test_shown_code_draws_the_same_data(spec):
    assert_same_chart(px.data.tips(), spec)


def test_shown_code_with_top_n_filters_and_grain():
    df = pd.DataFrame(
        {
            "when": pd.date_range("2024-01-01", periods=400, freq="D"),
            "store": [f"Store {i % 30}" for i in range(400)],
            "sales": range(400),
        }
    )
    assert_same_chart(df, ChartSpec(Kind.BAR, x="store", y=("sales",), agg="sum", top=10))
    assert_same_chart(df, ChartSpec(Kind.LINE, x="when", y=("sales",), agg="sum", grain="M"))
    assert_same_chart(
        df,
        ChartSpec(
            Kind.BAR, x="store", filters=(("when", "year", 2024), ("store", "==", "Store 3"))
        ),
    )


def test_code_is_readable():
    code = codegen.to_code(
        px.data.tips(),
        ChartSpec(Kind.BAR, x="day", y=("tip",), agg="mean"),
        "df = pd.read_csv(...)",
    )
    assert code.startswith("import pandas as pd\nimport plotly.express as px\n")
    assert 'd = d.groupby("day", as_index=False)["tip"].agg("mean")' in code
    assert code.rstrip().endswith("fig.show()")


@pytest.mark.parametrize(
    ("name", "line"),
    [
        ("sales.csv", 'df = pd.read_csv("sales.csv")'),
        ("data.tsv", 'df = pd.read_csv("data.tsv", sep="\\t")'),
        ("book.xlsx", 'df = pd.read_excel("book.xlsx")'),
    ],
)
def test_load_line(name, line):
    assert codegen.load_line(name) == line


def test_odd_column_names_are_quoted_safely():
    df = pd.DataFrame({'say "hi"': ["a", "b"], "n\\x": [1, 2]})
    assert_same_chart(df, ChartSpec(Kind.BAR, x='say "hi"', y=("n\\x",), agg="sum"))


@pytest.mark.parametrize("name", ["gapminder", "tips", "iris", "stocks", "carshare", "wind"])
def test_shown_code_matches_for_every_suggestion(name):
    from data_visualizer.load import clean
    from data_visualizer.profile import profile
    from data_visualizer.suggest import suggest

    df = clean(getattr(px.data, name)())
    for spec in suggest(df, profile(df)):
        assert_same_chart(df, spec)


def test_shown_code_for_ranked_and_compared_bars():
    gap = px.data.gapminder()
    year = (("year", "year", 2007),)
    bottom = ChartSpec(Kind.BAR, x="country", y=("lifeExp",), agg="mean", top=-5, others=False)
    assert_same_chart(gap, bottom.with_(filters=year))
    top = ChartSpec(Kind.BAR, x="country", y=("pop",), agg="sum", top=10, others=False)
    assert_same_chart(gap, top.with_(filters=year))
    picked = (("continent", "in", ("Asia", "Europe")),)
    assert_same_chart(gap, ChartSpec(Kind.BOX, x="continent", y=("lifeExp",), filters=picked))
