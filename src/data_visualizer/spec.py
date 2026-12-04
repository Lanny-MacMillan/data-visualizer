"""A chart described as data. Suggestions, typed requests and the builder all produce these."""

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from .profile import words


class Kind(StrEnum):
    LINE = "line"
    AREA = "area"
    BAR = "bar"
    SCATTER = "scatter"
    SCATTER3D = "scatter3d"
    HISTOGRAM = "histogram"
    BOX = "box"
    VIOLIN = "violin"
    HEATMAP = "heatmap"
    CORR = "corr"
    TREEMAP = "treemap"
    SUNBURST = "sunburst"
    DONUT = "donut"
    POLAR = "polar"
    MAP = "map"
    CHOROPLETH = "choropleth"


KIND_NAMES = {
    Kind.LINE: "Line",
    Kind.AREA: "Area",
    Kind.BAR: "Bar",
    Kind.SCATTER: "Scatter",
    Kind.SCATTER3D: "3D scatter",
    Kind.HISTOGRAM: "Histogram",
    Kind.BOX: "Box plot",
    Kind.VIOLIN: "Violin",
    Kind.HEATMAP: "Heatmap",
    Kind.CORR: "Correlation matrix",
    Kind.TREEMAP: "Treemap",
    Kind.SUNBURST: "Sunburst",
    Kind.DONUT: "Donut",
    Kind.POLAR: "Polar bar",
    Kind.MAP: "Point map",
    Kind.CHOROPLETH: "World map",
}

AGG_NAMES = {
    "sum": "Total",
    "mean": "Average",
    "median": "Median",
    "min": "Lowest",
    "max": "Highest",
    "count": "Count of",
}

GRAINS = {"h": "hour", "D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year"}
WEEKDAY_HOUR = "weekday_hour"

# Rows drawn as individual points are capped so the browser stays responsive.
SAMPLE_ROWS = 50_000


@dataclass(frozen=True)
class ChartSpec:
    """
    x       main dimension (time, category or a number)
    y       measures plotted against x; empty means "count rows"
    dims    extra dimensions: heatmap rows/columns, treemap levels, columns of a
            correlation matrix
    filters (column, op, value) with op "==" or "year"
    """

    kind: Kind
    x: str | None = None
    y: tuple[str, ...] = ()
    dims: tuple[str, ...] = ()
    color: str | None = None
    size: str | None = None
    z: str | None = None
    agg: str | None = None
    grain: str | None = None
    top: int | None = None
    filters: tuple[tuple[str, str, Any], ...] = ()
    title: str = ""
    reason: str = ""

    def with_(self, **changes) -> "ChartSpec":
        return replace(self, **changes)

    @property
    def columns(self) -> set[str]:
        used = {self.x, self.color, self.size, self.z, *self.y, *self.dims}
        used |= {f[0] for f in self.filters}
        return {c for c in used if c}


def pretty(name: str) -> str:
    """'gdpPercap' -> 'Gdp percap', 'total_bill' -> 'Total bill'."""
    text = " ".join(words(name)) or str(name)
    return text[0].upper() + text[1:]


def measure_label(spec: ChartSpec) -> str:
    if not spec.y:
        return "Rows"
    name = pretty(spec.y[0]).lower() if spec.agg else pretty(spec.y[0])
    if spec.agg == "count":
        return f"Count of {name}"
    return f"{AGG_NAMES[spec.agg]} {name}" if spec.agg else name
