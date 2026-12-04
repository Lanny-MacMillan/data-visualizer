"""Turn a ChartSpec into a Plotly figure.

The data prep is recorded step by step: each step is applied to the data and its
matching line of pandas is kept, so the code shown for a chart is the code that
actually produced it.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .spec import (
    GRAINS,
    SAMPLE_ROWS,
    WEEKDAY_HOUR,
    ChartSpec,
    Kind,
    measure_label,
    phrase,
    pretty,
)
from .theme import SCALE

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SAMPLE_3D = 5_000  # 3D views get slow to rotate with more points than this
MAX_CELLS = 15  # rows/columns kept on a heatmap axis
MAX_SLICES = 200  # leaves kept on a treemap or sunburst
DIVERGING = ["#F47067", "#1F2126", "#3B82F6"]


@dataclass
class Chart:
    data: pd.DataFrame
    code: list[str]
    func: str
    kwargs: dict[str, Any]
    after: list[tuple[str, Callable[[go.Figure], Any]]] = field(default_factory=list)
    sampled: bool = False


def lit(value: Any) -> str:
    """A Python literal for generated code. Strings use double quotes."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(lit(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{lit(k)}: {lit(v)}" for k, v in value.items()) + "}"
    if hasattr(value, "item"):  # numpy scalars
        value = value.item()
    return repr(value)


def col(name: str) -> str:
    return f"d[{lit(name)}]"


def value_column(spec: ChartSpec) -> str:
    return spec.y[0] if spec.y else "count"


def title_for(spec: ChartSpec) -> str:
    if spec.title:
        return spec.title
    measure = measure_label(spec)
    if spec.kind in (Kind.SCATTER, Kind.SCATTER3D):
        return f"{pretty(spec.y[0])} vs {phrase(spec.x)}"
    if spec.kind == Kind.HISTOGRAM:
        return f"Distribution of {phrase(spec.x)}"
    if spec.kind == Kind.CORR:
        return "How the numbers move together"
    if spec.kind == Kind.MAP:
        return f"{pretty(spec.color)} by location" if spec.color else "Locations"
    if spec.kind in (Kind.HEATMAP, Kind.SURFACE) and spec.grain == WEEKDAY_HOUR:
        return f"{measure} by weekday and hour"
    if spec.kind in (Kind.HEATMAP, Kind.SURFACE, Kind.TREEMAP, Kind.SUNBURST):
        return f"{measure} by " + " and ".join(phrase(d) for d in spec.dims)
    if spec.kind in (Kind.LINE, Kind.AREA) and len(spec.y) > 1:
        return ", ".join(spec.y) + " over time"
    if spec.kind in (Kind.LINE, Kind.AREA) and spec.color:
        return f"{measure} over time by {phrase(spec.color)}"
    by = phrase(spec.x) if spec.x else ""
    if spec.kind in (Kind.LINE, Kind.AREA) and spec.grain:
        by = GRAINS[spec.grain]
    return f"{measure} by {by}" if by else measure


class _Recorder:
    def __init__(self, df: pd.DataFrame):
        self.d = df
        self.code: list[str] = []

    def __call__(self, code: str, fn: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
        self.d = fn(self.d)
        self.code.append(code)


def is_label(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s))


def is_ordinal(s: pd.Series) -> bool:
    """Labels like '0-1', '1-2', '10+' that have a natural order."""
    return is_label(s) and s.astype(str).str.match(r"^\s*-?\d").mean() >= 0.9


ORDINAL_KEY = r'key=lambda s: s.str.extract(r"(-?[\d.]+)")[0].astype(float)'


def _ordinal_key(s: pd.Series) -> pd.Series:
    return s.str.extract(r"(-?[\d.]+)")[0].astype(float)


def _filters(r: _Recorder, spec: ChartSpec) -> None:
    keep = sorted(spec.columns)
    r(f"d = df.dropna(subset={lit(keep)})", lambda d: d.dropna(subset=keep))
    for name, op, value in spec.filters:
        if op == "in":
            values = list(value)
            r(
                f"d = d[{col(name)}.isin({lit(values)})]",
                lambda d, n=name, v=values: d[d[n].isin(v)],
            )
        elif op == "year" and pd.api.types.is_datetime64_any_dtype(r.d[name]):
            r(
                f"d = d[{col(name)}.dt.year == {lit(value)}]",
                lambda d, n=name, v=value: d[d[n].dt.year == v],
            )
        else:
            r(f"d = d[{col(name)} == {lit(value)}]", lambda d, n=name, v=value: d[d[n] == v])


def _group(r: _Recorder, keys: list[str], spec: ChartSpec, agg: str, sort: bool = True) -> None:
    by = keys[0] if len(keys) == 1 else keys
    sort_arg = "" if sort else ", sort=False"
    if spec.y:
        ys = list(spec.y)
        sel = lit(ys[0]) if len(ys) == 1 else lit(ys)
        r(
            f"d = d.groupby({lit(by)}, as_index=False{sort_arg})[{sel}].agg({lit(agg)})",
            lambda d: d.groupby(by, as_index=False, sort=sort)[ys[0] if len(ys) == 1 else ys].agg(
                agg
            ),
        )
    else:
        r(
            f'd = d.groupby({lit(by)}{sort_arg}).size().reset_index(name="count")',
            lambda d: d.groupby(by, sort=sort).size().reset_index(name="count"),
        )


def _top_other(r: _Recorder, x: str, spec: ChartSpec, agg: str, n: int) -> bool:
    """Keep the n biggest categories and fold the rest into 'Other'."""
    if not is_label(r.d[x]) or r.d[x].nunique() <= n:
        return False
    if spec.y:
        rank = f"d.groupby({lit(x)})[{lit(spec.y[0])}].agg({lit(agg)}).nlargest({n}).index"
        r(f"top = {rank}", lambda d: d)
        top = r.d.groupby(x)[spec.y[0]].agg(agg).nlargest(n).index
    else:
        r(f"top = {col(x)}.value_counts().nlargest({n}).index", lambda d: d)
        top = r.d[x].value_counts().nlargest(n).index
    r(
        f'd[{lit(x)}] = {col(x)}.where({col(x)}.isin(top), "Other")',
        lambda d: d.assign(**{x: d[x].where(d[x].isin(top), "Other")}),
    )
    return True


def skewed(s: pd.Series) -> bool:
    """Positive values spread over orders of magnitude read better on a log axis."""
    s = s.dropna()
    return bool(len(s) and s.min() > 0 and s.max() / s.median() > 50)


def _keep_rank(r: _Recorder, x: str, spec: ChartSpec, agg: str, n: int) -> None:
    """Keep only the n biggest groups (or smallest, when n is negative)."""
    pick = "nlargest" if n > 0 else "nsmallest"
    n = abs(n)
    if r.d[x].nunique() <= n:
        return
    if spec.y:
        rank = f"d.groupby({lit(x)})[{lit(spec.y[0])}].agg({lit(agg)}).{pick}({n}).index"
        keep = getattr(r.d.groupby(x)[spec.y[0]].agg(agg), pick)(n).index
    else:
        rank = f"{col(x)}.value_counts().{pick}({n}).index"
        keep = getattr(r.d[x].value_counts(), pick)(n).index
    r(f"keep = {rank}", lambda d: d)
    r(f"d = d[{col(x)}.isin(keep)]", lambda d: d[d[x].isin(keep)])


def _keep_top(r: _Recorder, name: str, n: int) -> None:
    if r.d[name].nunique() > n:
        r(
            f"d = d[{col(name)}.isin({col(name)}.value_counts().nlargest({n}).index)]",
            lambda d: d[d[name].isin(d[name].value_counts().nlargest(n).index)],
        )


def _sample(r: _Recorder, n: int = SAMPLE_ROWS) -> bool:
    if len(r.d) <= n:
        return False
    r(f"d = d.sample({n:_}, random_state=0)", lambda d: d.sample(n, random_state=0))
    return True


def build(df: pd.DataFrame, spec: ChartSpec) -> Chart:
    r = _Recorder(df)
    _filters(r, spec)
    value = value_column(spec)
    labels = {c: pretty(c) for c in sorted(spec.columns)}
    labels[value] = measure_label(spec)
    kw: dict[str, Any] = {}
    after: list[tuple[str, Callable[[go.Figure], Any]]] = []
    sampled = False
    k = spec.kind
    agg = spec.agg or ("sum" if spec.y else "count")
    if k in (Kind.LINE, Kind.AREA) and len(spec.y) > 1 and not spec.agg:
        agg = "mean"  # several series on one axis, like prices, are averaged when rolled up

    if k in (Kind.LINE, Kind.AREA):
        x = spec.x
        if spec.grain and pd.api.types.is_datetime64_any_dtype(r.d[x]):
            g = spec.grain
            r(
                f"d[{lit(x)}] = {col(x)}.dt.to_period({lit(g)}).dt.start_time",
                lambda d: d.assign(**{x: d[x].dt.to_period(g).dt.start_time}),
            )
        keys = [x] + ([spec.color] if spec.color else [])
        if spec.agg or not spec.y or r.d.duplicated(keys).any():
            _group(r, keys, spec, agg)
        r(f"d = d.sort_values({lit(x)})", lambda d: d.sort_values(x))
        ys = list(spec.y) if len(spec.y) > 1 else value
        kw = {"x": x, "y": ys, "color": spec.color}
        func = "line" if k == Kind.LINE else "area"

    elif k == Kind.BAR:
        x = spec.x
        other = False
        if spec.top and spec.others and spec.top > 0:
            other = _top_other(r, x, spec, agg, spec.top)
        elif spec.top:
            _keep_rank(r, x, spec, agg, spec.top)
        keys = [x] + ([spec.color] if spec.color else [])
        _group(r, keys, spec, agg)
        func = "bar"
        if is_ordinal(r.d[x]):
            r(
                f"d = d.sort_values({lit(x)}, {ORDINAL_KEY})",
                lambda d: d.sort_values(x, key=_ordinal_key),
            )
            kw = {"x": x, "y": value, "color": spec.color}
        elif is_label(r.d[x]):
            up = bool(spec.top and spec.top < 0)
            r(
                f"d = d.sort_values({lit(value)}, ascending={up})",
                lambda d: d.sort_values(value, ascending=up),
            )
            if other:
                r(
                    f'd = pd.concat([d[{col(x)} != "Other"], d[{col(x)} == "Other"]])',
                    lambda d: pd.concat([d[d[x] != "Other"], d[d[x] == "Other"]]),
                )
            kw = {"x": value, "y": x, "color": spec.color, "orientation": "h"}
            after.append(
                (
                    'fig.update_yaxes(autorange="reversed")',
                    lambda f: f.update_yaxes(autorange="reversed"),
                )
            )
        else:
            r(f"d = d.sort_values({lit(x)})", lambda d: d.sort_values(x))
            kw = {"x": x, "y": value, "color": spec.color}

    elif k in (Kind.SCATTER, Kind.SCATTER3D):
        sampled = _sample(r, SAMPLE_3D if k == Kind.SCATTER3D else SAMPLE_ROWS)
        kw = {"x": spec.x, "y": spec.y[0], "color": spec.color}
        if k == Kind.SCATTER3D:
            kw["z"] = spec.z
            func = "scatter_3d"
        else:
            kw["size"] = spec.size
            func = "scatter"
        if len(r.d) > 2000:
            kw["opacity"] = 0.6
        for axis, name in (("log_x", spec.x), ("log_y", spec.y[0])):
            if k == Kind.SCATTER and skewed(r.d[name]):
                kw[axis] = True

    elif k == Kind.HISTOGRAM:
        func = "histogram"
        kw = {"x": spec.x, "color": spec.color}
        if spec.color:
            _keep_top(r, spec.color, 6)
            kw["barmode"] = "overlay"
            kw["opacity"] = 0.7

    elif k in (Kind.BOX, Kind.VIOLIN):
        func = "box" if k == Kind.BOX else "violin"
        if spec.x:
            _keep_top(r, spec.x, MAX_CELLS)
        kw = {"x": spec.x, "y": spec.y[0], "color": spec.color}

    elif k in (Kind.HEATMAP, Kind.SURFACE):
        func = "imshow" if k == Kind.HEATMAP else "surface"
        if spec.grain == WEEKDAY_HOUR:
            x = spec.x
            r(
                f'd["weekday"] = {col(x)}.dt.day_name()',
                lambda d: d.assign(weekday=d[x].dt.day_name()),
            )
            r(f'd["hour"] = {col(x)}.dt.hour', lambda d: d.assign(hour=d[x].dt.hour))
            rows, cols = "weekday", "hour"
        else:
            rows, cols = spec.dims
            _keep_top(r, rows, MAX_CELLS)
            _keep_top(r, cols, MAX_CELLS)
        func_agg = "size" if not spec.y else agg
        values = f", values={lit(value)}" if spec.y else ""
        args = f"index={lit(rows)}, columns={lit(cols)}{values}, aggfunc={lit(func_agg)}"
        r(
            f"d = d.pivot_table({args})",
            lambda d: d.pivot_table(
                index=rows, columns=cols, values=spec.y[0] if spec.y else None, aggfunc=func_agg
            ),
        )
        if spec.grain == WEEKDAY_HOUR:
            r(f"d = d.reindex({lit(WEEKDAYS)})", lambda d: d.reindex(WEEKDAYS))
        names = {"x": pretty(cols), "y": pretty(rows), "color": measure_label(spec)}
        if k == Kind.SURFACE:
            kw = {"labels": names}
        else:
            kw = {"aspect": "auto", "labels": names}
            if r.d.size <= 80:
                kw["text_auto"] = ".3s"

    elif k == Kind.CORR:
        func = "imshow"
        cols = list(spec.dims)
        r(f"d = d[{lit(cols)}].corr().round(2)", lambda d: d[cols].corr().round(2))
        kw = {
            "text_auto": len(cols) <= 10,
            "zmin": -1,
            "zmax": 1,
            "color_continuous_scale": DIVERGING,
        }

    elif k in (Kind.TREEMAP, Kind.SUNBURST):
        func = k.value
        keys = list(spec.dims)
        _group(r, keys, spec, agg)
        if len(r.d) > MAX_SLICES:
            r(
                f"d = d.nlargest({MAX_SLICES}, {lit(value)})",
                lambda d: d.nlargest(MAX_SLICES, value),
            )
        kw = {"path": keys, "values": value, "color": keys[0]}

    elif k == Kind.DONUT:
        func = "pie"
        x = spec.x
        _top_other(r, x, spec, agg, spec.top or 5)
        _group(r, [x], spec, agg)
        kw = {"names": x, "values": value, "hole": 0.55}

    elif k == Kind.POLAR:
        func = "bar_polar"
        keys = [spec.x] + ([spec.color] if spec.color else [])
        _group(r, keys, spec, agg, sort=False)
        kw = {"r": value, "theta": spec.x, "color": spec.color}

    elif k == Kind.MAP:
        func = "scatter_map"
        lat, lon = spec.dims
        sampled = _sample(r)
        kw = {
            "lat": lat,
            "lon": lon,
            "color": spec.color,
            "size": spec.size,
            "zoom": _zoom(r.d, lat, lon),
        }
        kw["map_style"] = "carto-darkmatter"

    elif k == Kind.CHOROPLETH:
        func = "choropleth"
        x = spec.x
        _group(r, [x], spec, agg)
        iso = r.d[x].astype(str).str.fullmatch(r"[A-Z]{3}").all()
        kw = {"locations": x, "color": value, "locationmode": "ISO-3" if iso else "country names"}

    else:
        raise ValueError(f"Unknown chart kind: {k}")

    kw = {key: v for key, v in kw.items() if v is not None}
    if func not in ("imshow", "surface"):
        kw["labels"] = {c: label for c, label in labels.items() if c in r.d.columns}
    kw["title"] = title_for(spec)
    return Chart(data=r.d, code=r.code, func=func, kwargs=kw, after=after, sampled=sampled)


def _zoom(d: pd.DataFrame, lat: str, lon: str) -> int:
    span = max(d[lat].max() - d[lat].min(), d[lon].max() - d[lon].min(), 1e-3)
    return int(max(1, min(14, round(8.5 - 3.3 * math.log10(span * 10)))))


def surface(d: pd.DataFrame, labels: dict[str, str], title: str) -> go.Figure:
    """A pivot table drawn as a 3D surface. Plotly Express has no surface, so this uses go."""
    fig = go.Figure(go.Surface(z=d.to_numpy(), x=list(d.columns), y=list(d.index)))
    fig.update_layout(
        title=title,
        scene={
            "xaxis_title": labels["x"],
            "yaxis_title": labels["y"],
            "zaxis_title": labels["color"],
        },
    )
    return fig


def figure(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    chart = build(df, spec)
    if chart.func == "surface":
        fig = surface(chart.data, **chart.kwargs)
    else:
        fig = getattr(px, chart.func)(chart.data, **chart.kwargs)
    for _, fn in chart.after:
        fn(fig)
    style(fig, spec)
    return fig


def _points(fig: go.Figure) -> int:
    return sum(len(t.x) for t in fig.data if getattr(t, "x", None) is not None)


def style(fig: go.Figure, spec: ChartSpec) -> None:
    """Cosmetics that don't change what the chart says. Not part of the shown code."""
    fig.update_layout(
        height=420,
        title={"font": {"size": 14}, "x": 0, "xanchor": "left", "y": 0.98, "yanchor": "top"},
        margin={"t": 56},
    )
    fig.update_layout(legend={"orientation": "h", "y": -0.18, "title": None})
    if spec.kind == Kind.CHOROPLETH:
        fig.update_geos(
            bgcolor="rgba(0,0,0,0)",
            showframe=False,
            showcoastlines=False,
            landcolor="#17181C",
            showland=True,
            projection_type="natural earth",
            lataxis_range=[-58, 85],
        )
        fig.update_layout(margin={"l": 0, "r": 0, "b": 0})
        fig.update_coloraxes(colorbar={"thickness": 10, "len": 0.6})
    if spec.kind in (Kind.TREEMAP, Kind.SUNBURST):
        fig.update_traces(marker={"line": {"color": "#08090B", "width": 1}})
        fig.update_layout(margin={"t": 48, "l": 8, "r": 8, "b": 8})
    if spec.kind in (Kind.SCATTER3D, Kind.SURFACE):
        axis = {"backgroundcolor": "rgba(0,0,0,0)", "gridcolor": "#2A2D33", "showbackground": True}
        fig.update_scenes(xaxis=axis, yaxis=axis, zaxis=axis)
        fig.update_layout(height=520, margin={"l": 0, "r": 0, "b": 0})
    if spec.kind == Kind.SURFACE:
        fig.update_traces(
            colorscale=SCALE, colorbar={"thickness": 10, "len": 0.6}, selector={"type": "surface"}
        )
        fig.update_scenes(camera={"eye": {"x": 1.6, "y": -1.5, "z": 0.9}})
    if spec.kind == Kind.SCATTER3D:
        fig.update_traces(marker={"size": 3 if _points(fig) > 1000 else 5})
    if spec.kind == Kind.SCATTER and _points(fig) > 5000:
        fig.update_traces(marker={"size": 4})
    if spec.kind == Kind.HISTOGRAM:
        fig.update_yaxes(title="Rows")
