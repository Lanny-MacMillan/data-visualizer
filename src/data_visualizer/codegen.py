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


def surface_call(kwargs: dict) -> str:
    labels = kwargs["labels"]
    scene = {
        "xaxis_title": labels["x"],
        "yaxis_title": labels["y"],
        "zaxis_title": labels["color"],
    }
    return (
        "fig = go.Figure(go.Surface(z=d.to_numpy(), x=list(d.columns), y=list(d.index)))\n"
        f"fig.update_layout(title={lit(kwargs['title'])}, scene={lit(scene)})"
    )


def to_code(df: pd.DataFrame, spec: ChartSpec, load: str | None = None) -> str:
    """Runnable code for the chart. `load` is the line that creates `df`, if any."""
    chart = build(df, spec)
    lines = ["import pandas as pd", "import plotly.express as px"]
    if chart.func == "surface":
        lines.append("import plotly.graph_objects as go")
    lines.append("")
    if load:
        lines += [load, ""]
    lines += chart.code
    lines.append(
        surface_call(chart.kwargs) if chart.func == "surface" else call(chart.func, chart.kwargs)
    )
    lines += [code for code, _ in chart.after]
    lines.append("fig.show()")
    return "\n".join(lines) + "\n"
