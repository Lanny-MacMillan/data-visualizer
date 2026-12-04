"""The Python a user can copy to draw the same chart themselves."""

import pandas as pd

from .render import build, lit
from .spec import ChartSpec

LOADERS = {
    ".csv": "pd.read_csv",
    ".tsv": "pd.read_csv",
    ".txt": "pd.read_csv",
    ".xlsx": "pd.read_excel",
    ".parquet": "pd.read_parquet",
    ".json": "pd.read_json",
}


def load_line(filename: str) -> str:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ".csv"
    reader = LOADERS.get(ext, "pd.read_csv")
    sep = ', sep="\\t"' if ext == ".tsv" else ""
    return f"df = {reader}({lit(filename)}{sep})"


def call(func: str, kwargs: dict) -> str:
    args = ["d", *(f"{k}={lit(v)}" for k, v in kwargs.items())]
    one_line = f"fig = px.{func}({', '.join(args)})"
    if len(one_line) <= 88:
        return one_line
    return f"fig = px.{func}(\n" + "".join(f"    {a},\n" for a in args) + ")"


def to_code(df: pd.DataFrame, spec: ChartSpec, load: str | None = None) -> str:
    """Runnable code for the chart. `load` is the line that creates `df`, if any."""
    chart = build(df, spec)
    lines = ["import pandas as pd", "import plotly.express as px", ""]
    if load:
        lines += [load, ""]
    lines += chart.code
    lines.append(call(chart.func, chart.kwargs))
    lines += [code for code, _ in chart.after]
    lines.append("fig.show()")
    return "\n".join(lines) + "\n"
