"""Explaining a parsed request, other ways to draw it, and example requests."""

import pandas as pd

from .profile import Profile, Role
from .spec import WEEKDAY_HOUR, ChartSpec, Kind, phrase
from .suggest import TOP_BARS, categories, default_agg, measures

CHART_PHRASES = {
    Kind.LINE: "a line chart",
    Kind.AREA: "an area chart",
    Kind.BAR: "a bar chart",
    Kind.SCATTER: "a scatter plot",
    Kind.SCATTER3D: "a 3D scatter plot",
    Kind.HISTOGRAM: "a histogram",
    Kind.BOX: "a box plot",
    Kind.VIOLIN: "a violin plot",
    Kind.HEATMAP: "a heatmap",
    Kind.SURFACE: "a 3D surface",
    Kind.CORR: "a correlation matrix",
    Kind.TREEMAP: "a treemap",
    Kind.SUNBURST: "a sunburst",
    Kind.DONUT: "a donut chart",
    Kind.POLAR: "a polar bar chart",
    Kind.MAP: "a point map",
    Kind.CHOROPLETH: "a world map",
}
AGG_PHRASES = {
    "mean": "Average",
    "sum": "Total",
    "median": "Median",
    "max": "Highest",
    "min": "Lowest",
    "count": "Count of",
}
GRAIN_PHRASES = {"h": "hour", "D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year"}


def describe(spec: ChartSpec) -> str:
    """'Average of tip, grouped by day, as a bar chart'."""
    k = spec.kind
    parts: list[str] = []
    if k in (Kind.SCATTER, Kind.SCATTER3D):
        axes = f"{spec.y[0]} against {spec.x}" + (f" and {spec.z}" if spec.z else "")
        parts.append(axes[0].upper() + axes[1:])
    elif k == Kind.HISTOGRAM:
        parts.append(f"Spread of {spec.x}")
    elif k == Kind.CORR:
        parts.append("Correlations between " + ", ".join(spec.dims))
    elif k == Kind.MAP:
        parts.append(f"Each row placed by {spec.dims[0]} and {spec.dims[1]}")
    elif not spec.y:
        parts.append("Count of rows")
    elif spec.agg:
        names = " and ".join(spec.y)
        already = spec.agg == "sum" and names.lower().startswith(("total", "sum"))
        parts.append(names if already else f"{AGG_PHRASES[spec.agg]} {names}")
    else:
        parts.append(" and ".join(spec.y))

    if k in (Kind.BOX, Kind.VIOLIN):
        parts[0] = f"Spread of {spec.y[0]}"
    if spec.grain == WEEKDAY_HOUR:
        parts.append("by weekday and hour")
    elif k in (Kind.LINE, Kind.AREA) and spec.grain:
        parts.append(f"over {spec.x} by {GRAIN_PHRASES[spec.grain]}")
    elif k in (Kind.LINE, Kind.AREA):
        parts.append(f"over {spec.x}")
    elif k in (Kind.HEATMAP, Kind.SURFACE, Kind.TREEMAP, Kind.SUNBURST, Kind.CORR) and spec.dims:
        if k != Kind.CORR:
            parts.append("by " + " and ".join(spec.dims))
    elif k == Kind.CHOROPLETH:
        parts.append(f"for each {spec.x}")
    elif spec.x and k not in (Kind.SCATTER, Kind.SCATTER3D, Kind.HISTOGRAM):
        parts.append(f"grouped by {spec.x}")
    if spec.top and not spec.others and k == Kind.BAR:
        parts.append(f"top {spec.top}" if spec.top > 0 else f"bottom {-spec.top}")
    if spec.color and k not in (Kind.HEATMAP, Kind.SURFACE):
        parts.append(f"colored by {spec.color}")
    for name, op, value in spec.filters:
        if op == "year":
            parts.append(f"in {value}")
        elif op == "in":
            parts.append(f"only where {name} is " + " or ".join(map(str, value)))
        else:
            parts.append(f"only where {name} is {value}")
    parts.append(f"as {CHART_PHRASES[k]}")
    return ", ".join(parts)


def alternatives(spec: ChartSpec, df: pd.DataFrame, prof: Profile) -> list[ChartSpec]:
    """Other ways to draw the same request."""
    k, out = spec.kind, []
    f = spec.filters
    numbers = measures(prof)
    if k == Kind.BAR and spec.x:
        if spec.y:
            out.append(ChartSpec(Kind.BOX, x=spec.x, y=spec.y, filters=f))
        if (spec.agg in ("sum", None)) and df[spec.x].nunique() <= 6 and not spec.color:
            out.append(ChartSpec(Kind.DONUT, x=spec.x, y=spec.y, agg=spec.agg, filters=f))
        if spec.agg in ("sum", None):
            dims = (spec.x, spec.color) if spec.color else (spec.x,)
            out.append(ChartSpec(Kind.TREEMAP, dims=dims, y=spec.y, agg=spec.agg, filters=f))
        if spec.color:
            out.append(
                ChartSpec(
                    Kind.HEATMAP, dims=(spec.x, spec.color), y=spec.y, agg=spec.agg, filters=f
                )
            )
        if spec.y and not spec.color and df[spec.x].nunique() <= 12:
            out.append(ChartSpec(Kind.POLAR, x=spec.x, y=spec.y, agg=spec.agg or "sum", filters=f))
    elif k in (Kind.LINE, Kind.AREA):
        out.append(spec.with_(kind=Kind.AREA if k == Kind.LINE else Kind.LINE))
        if spec.y:
            out.append(ChartSpec(Kind.HISTOGRAM, x=spec.y[0], filters=f))
        col = prof.column(spec.x)
        if col.role == Role.DATE and col.has_time:
            out.append(
                ChartSpec(
                    Kind.HEATMAP,
                    x=spec.x,
                    y=spec.y[:1],
                    agg="mean" if spec.y else None,
                    grain=WEEKDAY_HOUR,
                    filters=f,
                )
            )
    elif k == Kind.SCATTER:
        others = [n for n in numbers if n not in (spec.x, spec.y[0])]
        if others:
            out.append(
                ChartSpec(
                    Kind.SCATTER3D, x=spec.x, y=spec.y, z=others[0], color=spec.color, filters=f
                )
            )
        if spec.color:
            out.append(ChartSpec(Kind.BOX, x=spec.color, y=spec.y, filters=f))
        out.append(ChartSpec(Kind.HISTOGRAM, x=spec.y[0], color=spec.color, filters=f))
        if len(numbers) >= 3:
            out.append(ChartSpec(Kind.CORR, dims=tuple(numbers[:12]), filters=f))
    elif k == Kind.HISTOGRAM:
        out.append(ChartSpec(Kind.BOX, x=spec.color, y=(spec.x,), filters=f))
        out.append(ChartSpec(Kind.VIOLIN, x=spec.color, y=(spec.x,), filters=f))
    elif k in (Kind.BOX, Kind.VIOLIN):
        out.append(spec.with_(kind=Kind.VIOLIN if k == Kind.BOX else Kind.BOX))
        out.append(ChartSpec(Kind.HISTOGRAM, x=spec.y[0], color=spec.x, filters=f))
        if spec.x:
            out.append(ChartSpec(Kind.BAR, x=spec.x, y=spec.y, agg="mean", filters=f))
    elif k in (Kind.HEATMAP, Kind.SURFACE):
        other = Kind.SURFACE if k == Kind.HEATMAP else Kind.HEATMAP
        out.append(spec.with_(kind=other))
    if k in (Kind.HEATMAP, Kind.SURFACE) and spec.dims:
        a, b = spec.dims
        out.append(ChartSpec(Kind.BAR, x=a, color=b, y=spec.y, agg=spec.agg, filters=f))
        out.append(ChartSpec(Kind.SUNBURST, dims=spec.dims, y=spec.y, agg=spec.agg, filters=f))
    elif k in (Kind.TREEMAP, Kind.SUNBURST):
        other = Kind.SUNBURST if k == Kind.TREEMAP else Kind.TREEMAP
        out.append(spec.with_(kind=other))
        out.append(
            ChartSpec(Kind.BAR, x=spec.dims[-1], y=spec.y, agg=spec.agg, top=TOP_BARS, filters=f)
        )
    elif k == Kind.DONUT:
        out.append(ChartSpec(Kind.BAR, x=spec.x, y=spec.y, agg=spec.agg, filters=f))
        out.append(ChartSpec(Kind.TREEMAP, dims=(spec.x,), y=spec.y, agg=spec.agg, filters=f))
    elif k == Kind.CHOROPLETH:
        out.append(ChartSpec(Kind.BAR, x=spec.x, y=spec.y, agg=spec.agg, top=TOP_BARS, filters=f))
    elif k == Kind.POLAR:
        out.append(
            ChartSpec(Kind.BAR, x=spec.x, y=spec.y, agg=spec.agg, color=spec.color, filters=f)
        )
    elif k == Kind.SCATTER3D:
        out.append(ChartSpec(Kind.SCATTER, x=spec.x, y=spec.y, color=spec.color, filters=f))
    seen, unique = {spec}, []
    for alt in out:
        if alt not in seen:
            seen.add(alt)
            unique.append(alt)
    return unique[:4]


def plural(name: str) -> str:
    text = phrase(name)
    if text.endswith("y") and not text.endswith(("ay", "ey", "oy")):
        return text[:-1] + "ies"
    return text if text.endswith("s") else text + "s"


def examples(df: pd.DataFrame, prof: Profile) -> list[str]:
    """Requests that show off what this dataset can do."""
    nums, cats = measures(prof), categories(df, prof)
    means = [n for n in nums if default_agg(n) == "mean"] or nums
    dates = prof.by_role(Role.DATE)
    stamps = [c.name for c in prof.columns if c.role == Role.DATE and c.has_time]
    out: list[str] = []
    if stamps and nums:
        out.append(f"{phrase(nums[0])} by weekday and hour")
    if dates and nums:
        out.append(f"{phrase(means[0])} over time")
    if prof.by_role(Role.LAT) and prof.by_role(Role.LON):
        out.append(f"{phrase(nums[0])} on a map" if nums else "map")
    elif prof.by_role(Role.COUNTRY) and nums:
        out.append(f"map of {phrase(means[0])}")
    if cats and nums:
        out.append(f"average {phrase(means[0])} by {phrase(cats[0])}")
    many = [c for c in prof.by_role(Role.CATEGORY, Role.COUNTRY) if prof.column(c).distinct > 10]
    if many and nums:
        out.append(f"top 10 {plural(many[0])} by {phrase(nums[0])}")
    if len(nums) >= 2:
        pair = df[nums].corr().abs().where(lambda c: c < 1).stack()
        if not pair.empty:
            x, y = pair.idxmax()
            small = [c for c in cats if prof.column(c).distinct <= 8]
            colored = f" colored by {phrase(small[0])}" if small else ""
            out.append(f"{phrase(y)} vs {phrase(x)}{colored}")
    if nums and cats:
        out.append(f"distribution of {phrase(means[0])} by {phrase(cats[0])}")
    elif nums:
        out.append(f"distribution of {phrase(nums[0])}")
    if not nums and cats:
        out.append(f"how many rows by {phrase(cats[0])}")
    unique = list(dict.fromkeys(out))
    return unique[:6]
