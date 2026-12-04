"""Pick the chart type and columns by hand."""

import pandas as pd
import streamlit as st

from ..profile import Profile, Role
from ..spec import AGG_NAMES, GRAINS, KIND_NAMES, WEEKDAY_HOUR, ChartSpec, Kind
from ..suggest import TOP_BARS, default_agg, measures
from .components import chart_card, page_header
from .state import Dataset, cached_profile, cached_suggestions

COUNT = "Count of rows"
NONE = "None"
AGGS = ["sum", "mean", "median", "min", "max", "count"]


def _pick(label: str, options: list, current, key: str, none: bool = False):
    opts = ([NONE] if none else []) + list(options)
    if not opts:
        return None
    index = opts.index(current) if current in opts else 0
    value = st.selectbox(label, opts, index=index, key=key)
    return None if value == NONE else value


def _measure(prof: Profile, current: ChartSpec, key: str) -> tuple[tuple[str, ...], str | None]:
    nums = measures(prof)
    now = current.y[0] if current.y else COUNT
    value = _pick("Value", [COUNT, *nums], now, key)
    if value == COUNT:
        return (), None
    agg_now = current.agg if current.agg in AGGS else default_agg(value)
    agg = st.selectbox(
        "Combine with",
        AGGS,
        index=AGGS.index(agg_now),
        format_func=lambda a: AGG_NAMES[a].replace(" of", "").capitalize(),
        key=f"{key}-agg",
    )
    return (value,), agg


def controls(ds: Dataset, prof: Profile, start: ChartSpec) -> ChartSpec:
    nums = measures(prof)
    cats = prof.by_role(Role.CATEGORY, Role.COUNTRY)
    dates = prof.by_role(Role.DATE)
    groups = cats + dates + nums
    stamps = [c.name for c in prof.columns if c.role == Role.DATE and c.has_time]
    kinds = [k for k in Kind if available(k, prof)]
    kind = st.selectbox(
        "Chart type",
        kinds,
        index=kinds.index(start.kind) if start.kind in kinds else 0,
        format_func=lambda k: KIND_NAMES[k],
        key="b-kind",
    )
    s = start if start.kind == kind else ChartSpec(kind)

    if kind == Kind.BAR:
        x = _pick("Group by", groups, s.x, "b-x")
        y, agg = _measure(prof, s, "b-y")
        color = _pick("Split by", [c for c in cats if c != x], s.color, "b-color", none=True)
        top = st.slider("Most bars", 3, 40, s.top if s.top and s.top > 0 else TOP_BARS, key="b-top")
        return ChartSpec(kind, x=x, y=y, agg=agg, color=color, top=top)
    if kind in (Kind.LINE, Kind.AREA):
        x = _pick("Along", dates + nums, s.x, "b-x")
        ys = st.multiselect("Values", nums, default=[v for v in s.y if v in nums], key="b-ys")
        agg = None
        if len(ys) <= 1:
            spec_y, agg = _measure(prof, s.with_(y=tuple(ys[:1])), "b-y") if ys else ((), None)
            ys = list(spec_y)
        grain = None
        if x and pd.api.types.is_datetime64_any_dtype(ds.df[x]):
            grains = list(GRAINS)
            grain = st.selectbox(
                "Per",
                grains,
                index=grains.index(s.grain) if s.grain in grains else 1,
                format_func=GRAINS.get,
                key="b-grain",
            )
            agg = agg or ("mean" if ys else None)
        color = (
            _pick("Line for each", cats, s.color, "b-color", none=True) if len(ys) <= 1 else None
        )
        return ChartSpec(kind, x=x, y=tuple(ys), agg=agg, grain=grain, color=color)
    if kind in (Kind.SCATTER, Kind.SCATTER3D):
        x = _pick("Across (x)", nums, s.x, "b-x")
        y = _pick("Up (y)", [n for n in nums if n != x], s.y[0] if s.y else None, "b-y")
        z = None
        if kind == Kind.SCATTER3D:
            z = _pick("Depth (z)", [n for n in nums if n not in (x, y)], s.z, "b-z")
        color = _pick("Color", cats + nums, s.color, "b-color", none=True)
        size = None
        if kind == Kind.SCATTER:
            positive = [n for n in nums if (ds.df[n].dropna() >= 0).all()]
            size = _pick("Size", positive, s.size, "b-size", none=True)
        return ChartSpec(kind, x=x, y=(y,) if y else (), z=z, color=color, size=size)
    if kind == Kind.HISTOGRAM:
        x = _pick("Value", nums, s.x, "b-x")
        color = _pick("Overlay by", cats, s.color, "b-color", none=True)
        return ChartSpec(kind, x=x, color=color)
    if kind in (Kind.BOX, Kind.VIOLIN):
        y = _pick("Value", nums, s.y[0] if s.y else None, "b-y")
        x = _pick("Group by", cats, s.x, "b-x", none=True)
        return ChartSpec(kind, x=x, y=(y,) if y else ())
    if kind in (Kind.HEATMAP, Kind.SURFACE):
        modes = (["Weekday × hour"] if stamps else []) + (
            ["Two categories"] if len(cats) >= 2 else []
        )
        first = "Weekday × hour" if s.grain == WEEKDAY_HOUR and stamps else modes[-1]
        mode = st.segmented_control("Layout", modes, default=first, key="b-mode") or first
        y, agg = _measure(prof, s, "b-y")
        if mode == "Weekday × hour":
            x = _pick("Timestamp", stamps, s.x, "b-x")
            return ChartSpec(kind, x=x, y=y, agg=agg or ("mean" if y else None), grain=WEEKDAY_HOUR)
        rows = _pick("Rows", cats, s.dims[0] if s.dims else None, "b-rows")
        cols = _pick(
            "Columns",
            [c for c in cats if c != rows],
            s.dims[1] if len(s.dims) > 1 else None,
            "b-cols",
        )
        return ChartSpec(kind, dims=(rows, cols), y=y, agg=agg)
    if kind == Kind.CORR:
        default = list(s.dims) or nums[:8]
        cols = st.multiselect("Numbers", nums, default=default, key="b-dims")
        return ChartSpec(kind, dims=tuple(cols))
    if kind in (Kind.TREEMAP, Kind.SUNBURST):
        levels = st.multiselect(
            "Levels, outermost first",
            cats,
            default=list(s.dims) or cats[:2],
            max_selections=3,
            key="b-dims",
        )
        y, agg = _measure(prof, s, "b-y")
        return ChartSpec(kind, dims=tuple(levels), y=y, agg=agg)
    if kind == Kind.DONUT:
        x = _pick("Slices", cats, s.x, "b-x")
        y, agg = _measure(prof, s, "b-y")
        return ChartSpec(kind, x=x, y=y, agg=agg)
    if kind == Kind.POLAR:
        x = _pick("Around the circle", cats, s.x, "b-x")
        y, agg = _measure(prof, s, "b-y")
        color = _pick("Stack by", [c for c in cats if c != x], s.color, "b-color", none=True)
        return ChartSpec(kind, x=x, y=y, agg=agg or "sum", color=color)
    if kind == Kind.MAP:
        lat, lon = prof.by_role(Role.LAT)[0], prof.by_role(Role.LON)[0]
        color = _pick("Color", nums + cats, s.color, "b-color", none=True)
        positive = [n for n in nums if (ds.df[n].dropna() >= 0).all()]
        size = _pick("Size", positive, s.size, "b-size", none=True)
        return ChartSpec(kind, dims=(lat, lon), color=color, size=size)
    if kind == Kind.CHOROPLETH:
        x = _pick("Country column", prof.by_role(Role.COUNTRY), s.x, "b-x")
        y, agg = _measure(prof, s, "b-y")
        return ChartSpec(kind, x=x, y=y, agg=agg)
    return s


def available(kind: Kind, prof: Profile) -> bool:
    nums = len(prof.by_role(Role.NUMBER))
    cats = len(prof.by_role(Role.CATEGORY, Role.COUNTRY))
    dates = prof.by_role(Role.DATE)
    stamps = any(c.has_time for c in prof.columns if c.role == Role.DATE)
    return {
        Kind.BAR: cats + nums + len(dates) > 0,
        Kind.LINE: bool(dates) or nums >= 2,
        Kind.AREA: bool(dates) or nums >= 2,
        Kind.SCATTER: nums >= 2,
        Kind.SCATTER3D: nums >= 3,
        Kind.HISTOGRAM: nums >= 1,
        Kind.BOX: nums >= 1,
        Kind.VIOLIN: nums >= 1,
        Kind.HEATMAP: cats >= 2 or stamps,
        Kind.SURFACE: cats >= 2 or stamps,
        Kind.CORR: nums >= 2,
        Kind.TREEMAP: cats >= 1,
        Kind.SUNBURST: cats >= 1,
        Kind.DONUT: cats >= 1,
        Kind.POLAR: cats >= 1 and nums >= 1,
        Kind.MAP: bool(prof.by_role(Role.LAT)) and bool(prof.by_role(Role.LON)),
        Kind.CHOROPLETH: bool(prof.by_role(Role.COUNTRY)),
    }[kind]


def ready(spec: ChartSpec) -> str | None:
    """Why the spec can't be drawn yet, or None when it can."""
    needs_x = {Kind.BAR, Kind.LINE, Kind.AREA, Kind.HISTOGRAM, Kind.DONUT, Kind.POLAR}
    if spec.kind in needs_x and not spec.x:
        return "Pick a column to chart."
    if spec.kind in (Kind.SCATTER, Kind.SCATTER3D) and not (spec.x and spec.y):
        return "Pick two numbers."
    if spec.kind == Kind.SCATTER3D and not spec.z:
        return "Pick a third number."
    if spec.kind in (Kind.BOX, Kind.VIOLIN) and not spec.y:
        return "Pick a number."
    if spec.kind == Kind.CORR and len(spec.dims) < 2:
        return "Pick at least two numbers."
    if spec.kind in (Kind.TREEMAP, Kind.SUNBURST) and not spec.dims:
        return "Pick at least one level."
    grid = spec.kind in (Kind.HEATMAP, Kind.SURFACE)
    if grid and spec.grain != WEEKDAY_HOUR and (len(spec.dims) < 2 or None in spec.dims):
        return "Pick two categories."
    return None


def render(ds: Dataset) -> None:
    prof = cached_profile(ds.id, ds.df)
    page_header("Build", "Make your own chart", "Choose the chart type and columns yourself.")
    suggested = cached_suggestions(ds.id, ds.df)
    start = st.session_state.get("build_spec") or (
        suggested[0] if suggested else ChartSpec(Kind.BAR)
    )
    left, right = st.columns([1, 2.6], gap="large")
    with left, st.container(border=True):
        spec = controls(ds, prof, start)
    st.session_state["build_spec"] = spec
    with right:
        problem = ready(spec)
        if problem:
            st.info(problem)
        else:
            chart_card(ds, spec, key="build", reason="", editable=False)
