"""Turn a typed request like "average tip by day for smokers" into a chart.

No language model involved. The request is split into words and read in passes:

1. fixed phrases ("over time", "how many", "colored by", "top 10")
2. column names, allowing plurals, prefixes ("pop" in "population") and typos
3. values inside category columns ("Sunday" -> day == "Sun"), which become filters
4. single keywords: averages, chart types, "by"/"per", time grains, years

The pieces are then put together into a ChartSpec, with a sentence saying how
the request was read so the user can tell when it guessed wrong.
"""

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher, get_close_matches

import pandas as pd

from .profile import Profile, Role, words
from .spec import WEEKDAY_HOUR, ChartSpec, Kind, phrase
from .suggest import (
    DIRECTION_WORDS,
    TOP_BARS,
    categories,
    default_agg,
    latest_period,
    measures,
    nested,
    pick_grain,
)

AGG_WORDS = {
    "average": "mean", "avg": "mean", "mean": "mean", "typical": "mean",
    "total": "sum", "sum": "sum", "overall": "sum",
    "median": "median",
    "max": "max", "maximum": "max", "highest": "max", "biggest": "max", "largest": "max",
    "min": "min", "minimum": "min", "lowest": "min", "smallest": "min",
    "count": "count",
}  # fmt: skip

CHART_WORDS = {
    "line": Kind.LINE, "lines": Kind.LINE,
    "area": Kind.AREA,
    "bar": Kind.BAR, "bars": Kind.BAR, "column": Kind.BAR, "ranking": Kind.BAR,
    "scatter": Kind.SCATTER,
    "histogram": Kind.HISTOGRAM, "distribution": Kind.HISTOGRAM, "spread": Kind.HISTOGRAM,
    "box": Kind.BOX, "boxplot": Kind.BOX,
    "violin": Kind.VIOLIN,
    "heatmap": Kind.HEATMAP,
    "treemap": Kind.TREEMAP,
    "sunburst": Kind.SUNBURST,
    "pie": Kind.DONUT, "donut": Kind.DONUT, "share": Kind.DONUT, "proportion": Kind.DONUT,
    "3d": Kind.SCATTER3D,
    "polar": Kind.POLAR, "radar": Kind.POLAR, "compass": Kind.POLAR,
    "map": Kind.MAP, "maps": Kind.MAP, "where": None,
    "correlation": Kind.CORR, "correlations": Kind.CORR, "corr": Kind.CORR,
}  # fmt: skip

GRAIN_WORDS = {
    "hour": "h", "hours": "h", "hourly": "h",
    "day": "D", "days": "D", "daily": "D",
    "week": "W", "weeks": "W", "weekly": "W",
    "month": "M", "months": "M", "monthly": "M",
    "quarter": "Q", "quarters": "Q", "quarterly": "Q",
    "year": "Y", "years": "Y", "yearly": "Y", "annual": "Y", "annually": "Y",
}  # fmt: skip

# Fixed phrases, longest first. Each maps to a (kind, value) item.
PHRASES = [
    (("relationship", "between"), ("marker", "rel")),
    (("correlation", "between"), ("marker", "rel")),
    (("broken", "down", "by"), ("marker", "by")),
    (("over", "the", "years"), ("time", None)),
    (("weekday", "and", "hour"), ("weekhour", None)),
    (("day", "of", "week"), ("weekhour", None)),
    (("day", "of", "the", "week"), ("weekhour", None)),
    (("hour", "of", "the", "week"), ("weekhour", None)),
    (("time", "of", "week"), ("weekhour", None)),
    (("over", "time"), ("time", None)),
    (("how", "many"), ("agg", "count")),
    (("number", "of"), ("agg", "count")),
    (("colored", "by"), ("marker", "color")),
    (("coloured", "by"), ("marker", "color")),
    (("color", "by"), ("marker", "color")),
    (("colour", "by"), ("marker", "color")),
    (("split", "by"), ("marker", "color")),
    (("for", "each"), ("marker", "by")),
    (("grouped", "by"), ("marker", "by")),
    (("box", "plot"), ("chart", Kind.BOX)),
    (("heat", "map"), ("chart", Kind.HEATMAP)),
    (("tree", "map"), ("chart", Kind.TREEMAP)),
]

MARKERS = {"by": "by", "per": "by", "across": "by", "vs": "vs", "versus": "vs", "against": "vs"}
TIME_WORDS = {"trend", "trends", "timeline", "time", "history"}
NEGATIONS = {"non", "not", "no", "without"}
YES_NO = {"yes", "no", "true", "false", "y", "n"}

SYNONYMS = {"gender": "sex", "sex": "gender", "nation": "country", "nations": "country"}

# Words too generic to stand in for a longer column name on their own.
GENERIC = {"total", "count", "sum", "avg", "mean", "num", "number", "id", "no", "of", "per", "rate"}

_STOPWORDS = """
    a an the of and or for in on at to is are was be as with from into than then show
    me give i want see lets let make draw plot chart graph what whats which how does do
    did can could would where all data each between compare comparing over vs only just
    my our their its it this that these those values value
"""
STOPWORDS = set(_STOPWORDS.split())


@dataclass
class Answer:
    spec: ChartSpec | None
    read_as: str = ""
    ignored: list[str] = field(default_factory=list)
    message: str | None = None
    suggestions: list[str] = field(default_factory=list)
    alternatives: list[ChartSpec] = field(default_factory=list)


@dataclass
class Item:
    pos: int
    kind: str  # column, value, marker, agg, chart, grain, time, weekhour, year, top, neg, and
    value: object = None
    extra: object = None


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and word[:-2].endswith(("x", "sh", "ch", "ss")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def word_match(want: str, toks: list[str], j: int) -> int:
    """How many request words starting at j spell `want` (0, 1 or 2)."""
    if j >= len(toks):
        return 0
    t = toks[j]
    if t in (want, want + "s") or singular(t) == want:
        return 1
    if SYNONYMS.get(t) == want:
        return 1
    if len(want) >= 3 and t.startswith(want) and t not in STOPWORDS:
        return 1
    # Swapped letters: "dya" -> "day"
    swapped = sum(a != b for a, b in zip(t, want, strict=False)) == 2
    if len(t) == len(want) >= 3 and sorted(t) == sorted(want) and swapped:
        return 1
    if len(want) >= 5 and len(t) >= 5 and SequenceMatcher(None, t, want).ratio() >= 0.85:
        return 1
    # "per capita" -> "percap"
    joined = t + toks[j + 1] if j + 1 < len(toks) else t
    if len(want) >= 5 and len(t) < len(want) and joined.startswith(want):
        return 2
    return 0


def phrase_match(alias: list[str], toks: list[str], i: int) -> int:
    k = i
    for want in alias:
        used = word_match(want, toks, k)
        if not used:
            return 0
        k += used
    return k - i


def aliases(name: str) -> list[list[str]]:
    parts = words(name)
    out = [parts]
    if len(parts) > 1:
        out.append(["".join(parts)])
    return out


def partial_aliases(names: list[str]) -> dict[str, list[str]]:
    """Single words that point at one column: "bill" -> total_bill, "gdp" -> gdpPercap."""
    owners: dict[str, list[str]] = {}
    for name in names:
        parts = words(name)
        if len(parts) < 2:
            continue
        for w in set(parts):
            skip = w in GENERIC or w in GRAIN_WORDS or w in TIME_WORDS or w in STOPWORDS
            if len(w) >= 3 and not skip:
                owners.setdefault(w, []).append(name)
    return {w: names_[0] for w, names_ in owners.items() if len(names_) == 1}


class _Reader:
    def __init__(self, text: str, df: pd.DataFrame, prof: Profile):
        self.toks = tokenize(text)
        self.df, self.prof = df, prof
        self.used = [False] * len(self.toks)
        self.items: list[Item] = []

    def free(self, i: int, n: int) -> bool:
        return i + n <= len(self.toks) and not any(self.used[i : i + n])

    def take(self, i: int, n: int, kind: str, value=None, extra=None) -> None:
        for k in range(i, i + n):
            self.used[k] = True
        self.items.append(Item(i, kind, value, extra))

    def phrases(self) -> None:
        has_clock = any(c.has_time for c in self.prof.columns if c.role == Role.DATE)
        for words_, (kind, value) in sorted(PHRASES, key=lambda p: -len(p[0])):
            n = len(words_)
            for i in range(len(self.toks) - n + 1):
                if self.free(i, n) and tuple(self.toks[i : i + n]) == words_:
                    if kind == "weekhour" and not has_clock:
                        continue
                    self.take(i, n, kind, value)
        for i, t in enumerate(self.toks):
            ranked = t in ("top", "bottom") and i + 1 < len(self.toks)
            if ranked and self.toks[i + 1].isdigit() and self.free(i, 2):
                self.take(i, 2, "top", int(self.toks[i + 1]), t)

    def columns(self) -> None:
        chartable = [
            c.name
            for c in self.prof.columns
            if c.role not in (Role.TEXT, Role.EMPTY, Role.CONSTANT)
        ]
        found = []
        candidates = [(name, alias, True) for name in chartable for alias in aliases(name)]
        candidates += [(name, [w], False) for w, name in partial_aliases(chartable).items()]
        for name, alias, full in candidates:
            for i in range(len(self.toks)):
                n = phrase_match(alias, self.toks, i)
                if n:
                    exact = " ".join(self.toks[i : i + n]) in (" ".join(alias), name.lower())
                    found.append((n, full, exact, len("".join(alias)), i, name))
        order = sorted(found, key=lambda f: (-f[0], not f[1], not f[2], -f[3], f[4]))
        for n, _, _, _, i, name in order:
            if not self.free(i, n):
                continue
            if name in [it.value for it in self.items if it.kind == "column"]:
                # Named twice ("smokers vs non smokers"): note it, but keep one mention.
                self.take(i, n, "again", name)
            else:
                self.take(i, n, "column", name)

    def values(self) -> None:
        lookup: dict[str, tuple[str, str]] = {}
        for c in self.prof.columns:
            if c.role not in (Role.CATEGORY, Role.COUNTRY) or c.distinct > 500:
                continue
            for v in self.df[c.name].dropna().unique():
                if isinstance(v, str) and v.lower() not in YES_NO:
                    lookup.setdefault(v.lower(), (c.name, v))
        if not lookup:
            return
        by_words = {k: tokenize(k) for k in lookup}
        for key, parts in sorted(by_words.items(), key=lambda kv: -len(kv[1])):
            n = len(parts)
            for i in range(len(self.toks) - n + 1):
                if not self.free(i, n) or not parts:
                    continue
                window = self.toks[i : i + n]
                same = window == parts
                prefix = n == 1 and len(key) >= 3 and window[0].startswith(key)
                if (same or prefix or (n == 1 and singular(window[0]) == key)) and (
                    window[0] not in STOPWORDS and window[0] not in AGG_WORDS
                ):
                    self.take(i, n, "value", *lookup[key])

    def keywords(self) -> None:
        dates = self.prof.by_role(Role.DATE)
        known = [*AGG_WORDS, *(w for w, k in CHART_WORDS.items() if k)]
        for i, t in enumerate(self.toks):
            if self.used[i]:
                continue
            if len(t) >= 4 and t not in STOPWORDS and t not in known:
                # Typos like "averge" or "histgram"
                t = (get_close_matches(t, known, n=1, cutoff=0.8) or [t])[0]
            if t in AGG_WORDS:
                self.take(i, 1, "agg", AGG_WORDS[t])
            elif t in MARKERS:
                self.take(i, 1, "marker", MARKERS[t])
            elif t in CHART_WORDS and CHART_WORDS[t]:
                self.take(i, 1, "chart", CHART_WORDS[t])
            elif t in GRAIN_WORDS and dates:
                self.take(i, 1, "grain", GRAIN_WORDS[t])
            elif t in TIME_WORDS:
                self.take(i, 1, "time")
            elif t == "weekday" and dates:
                self.take(i, 1, "weekhour")
            elif t in NEGATIONS:
                self.take(i, 1, "neg")
            elif t == "and":
                self.take(i, 1, "and")
            elif re.fullmatch(r"(18|19|20)\d\d", t) and dates:
                self.take(i, 1, "year", int(t))

    def read(self) -> list[Item]:
        self.phrases()
        self.columns()
        self.values()
        self.keywords()
        return sorted(self.items, key=lambda it: it.pos)

    def ignored(self) -> list[str]:
        return [
            t for t, u in zip(self.toks, self.used, strict=True) if not u and t not in STOPWORDS
        ]


@dataclass
class _Parts:
    measures: list[str] = field(default_factory=list)
    dims: list[str] = field(default_factory=list)
    by: list[str] = field(default_factory=list)  # dims named right after "by"/"per"
    vs: list[str] = field(default_factory=list)
    rel: bool = False
    color: str | None = None
    filters: list[tuple[str, str, object]] = field(default_factory=list)
    agg: str | None = None
    chart: Kind | None = None
    grain: str | None = None
    time: bool = False
    weekhour: bool = False
    top: int | None = None


def yes_value(s: pd.Series, negate: bool) -> object | None:
    """For a yes/no column, the value that means yes (or no when negated)."""
    values = list(s.dropna().unique())
    if len(values) != 2 or not {str(v).lower() for v in values} <= YES_NO | {"1", "0"}:
        return None
    truthy = [v for v in values if str(v).lower() in ("yes", "true", "y", "1")]
    falsy = [v for v in values if v not in truthy]
    return (falsy if negate else truthy)[0] if truthy and falsy else None


def gather(items: list[Item], df: pd.DataFrame, prof: Profile) -> _Parts:
    p = _Parts()
    marker: str | None = None
    last_marker: str | None = None
    negate = False
    numbers_named = sum(it.kind == "column" and prof.role(it.value) == Role.NUMBER for it in items)
    comparing = numbers_named < 2 and any(it.kind == "marker" and it.value == "vs" for it in items)
    for it in items:
        if it.kind == "again":
            continue
        if it.kind == "marker":
            marker = it.value
            if marker == "vs" and p.measures and not p.vs:
                # "tip vs total bill": the number before "vs" goes on the y axis.
                p.vs.append(p.measures.pop())
            p.rel = p.rel or marker == "rel"
            continue
        if it.kind == "and":
            # "by day and time" carries "by" on to the next column.
            marker = last_marker
            continue
        if it.kind == "neg":
            negate = True
            continue
        if it.kind == "column":
            name, role = it.value, prof.role(it.value)
            # "for smokers" filters to smokers; "smokers vs non smokers" compares them.
            plain = marker not in ("by", "color") and not comparing
            yes = yes_value(df[name], negate) if plain else None
            if yes is not None and role == Role.CATEGORY:
                p.filters.append((name, "==", yes))
            elif marker == "color":
                p.color = name
            elif marker in ("rel", "vs") and role == Role.NUMBER:
                p.vs.append(name)
            elif marker == "by" and role != Role.LAT and role != Role.LON:
                p.by.append(name)
            elif role == Role.NUMBER:
                p.measures.append(name)
            elif role in (Role.CATEGORY, Role.COUNTRY, Role.DATE, Role.ID):
                p.dims.append(name)
            negate = False
            last_marker, marker = marker, None
            continue
        negate = False
        if it.kind == "value":
            p.filters.append((it.value, "==", it.extra))
        elif it.kind == "agg":
            p.agg = it.value
        elif it.kind == "chart":
            p.chart = it.value
        elif it.kind == "grain":
            p.grain = it.value
            p.time = True
        elif it.kind == "time":
            p.time = True
        elif it.kind == "weekhour":
            p.weekhour = True
        elif it.kind == "top":
            p.top = -it.value if it.extra == "bottom" else it.value
        elif it.kind == "year":
            p.filters.append((prof.by_role(Role.DATE)[0], "year", it.value))
    # "dinner vs lunch": two values of one column compare that column.
    counts: dict[str, list] = {}
    for name, op, value in p.filters:
        if op == "==":
            counts.setdefault(name, []).append(value)
    compared = [name for name, values in counts.items() if len(values) >= 2]
    for name in compared:
        values = counts[name]
        p.filters = [f for f in p.filters if f[0] != name]
        if df[name].nunique() > len(values):
            p.filters.append((name, "in", tuple(values)))
    if compared:
        p.dims.insert(0, compared[0])
    if len(p.vs) == 1:
        p.measures.insert(0, p.vs.pop())
    # A category that is only there to be filtered ("where time is dinner") isn't a dimension.
    filtered = {f[0] for f in p.filters if f[1] == "=="}
    p.dims = [d for d in p.dims if d not in filtered]
    # "countries by population": with no other number, a number after "by" is what's measured.
    by_numbers = [d for d in p.by if prof.role(d) == Role.NUMBER]
    if by_numbers and not p.measures and (p.dims or len(p.by) > len(by_numbers)):
        p.measures = by_numbers[:1]
        p.by = [d for d in p.by if d != by_numbers[0]]
    return p


def ask(text: str, df: pd.DataFrame, prof: Profile) -> Answer:
    if not text.strip():
        return Answer(None, message="Type what you'd like to see.", suggestions=examples(df, prof))
    reader = _Reader(text, df, prof)
    parts = gather(reader.read(), df, prof)
    ignored = reader.ignored()
    spec = assemble(parts, df, prof)
    if spec is None:
        return Answer(
            None,
            ignored=ignored,
            message=no_match_message(reader, prof),
            suggestions=examples(df, prof),
        )
    return Answer(
        spec,
        read_as=describe(spec),
        ignored=ignored,
        alternatives=alternatives(spec, df, prof),
    )


def no_match_message(reader: _Reader, prof: Profile) -> str:
    names = [c.name for c in prof.columns if c.role not in (Role.EMPTY, Role.CONSTANT)]
    close = []
    for t in reader.ignored():
        close += get_close_matches(t, [n.lower() for n in names], n=1, cutoff=0.6)
    hint = f" Did you mean {', '.join(sorted(set(close)))}?" if close else ""
    return "I couldn't match that to any column." + hint + " The columns are: " + ", ".join(names)


def _pick_date(df: pd.DataFrame, prof: Profile, parts: _Parts) -> str | None:
    named = [d for d in parts.by + parts.dims if prof.role(d) == Role.DATE]
    if named:
        return named[0]
    dates = prof.by_role(Role.DATE)
    return dates[0] if dates else None


def assemble(p: _Parts, df: pd.DataFrame, prof: Profile) -> ChartSpec | None:
    numbers = measures(prof)
    count = p.agg == "count"
    agg = None if count else p.agg
    filters = tuple(p.filters)
    has_year = any(op == "year" for _, op, _ in filters)
    latest = () if has_year else latest_period(df, prof)
    cat_dims = [d for d in p.by + p.dims if prof.role(d) != Role.DATE]
    ms = p.measures
    m = ms[0] if ms else None
    y = () if count or not m else (m,)

    def bar_agg(name: str | None) -> str | None:
        if not name or count:
            return None
        return agg or default_agg(name)

    chart = p.chart
    # Explicit maps
    if chart == Kind.MAP:
        lat, lon = prof.by_role(Role.LAT), prof.by_role(Role.LON)
        if lat and lon:
            return ChartSpec(Kind.MAP, dims=(lat[0], lon[0]), color=m or p.color, filters=filters)
        countries = prof.by_role(Role.COUNTRY)
        if countries:
            value = m or (numbers[0] if numbers else None)
            return ChartSpec(
                Kind.CHOROPLETH,
                x=countries[0],
                y=(value,) if value and not count else (),
                agg=bar_agg(value),
                filters=filters + latest,
            )
        return None

    if chart == Kind.CORR:
        cols = tuple(ms if len(ms) >= 2 else numbers[:12])
        return ChartSpec(Kind.CORR, dims=cols, filters=filters) if len(cols) >= 2 else None

    if chart == Kind.SCATTER3D:
        pool = ms + p.vs + [n for n in numbers if n not in ms + p.vs]
        if len(pool) < 3:
            return None
        color = p.color or (cat_dims[0] if cat_dims else None)
        return ChartSpec(
            Kind.SCATTER3D, x=pool[1], y=(pool[0],), z=pool[2], color=color, filters=filters
        )

    # Weekday x hour
    if p.weekhour:
        stamps = [c.name for c in prof.columns if c.role == Role.DATE and c.has_time]
        if stamps:
            return ChartSpec(
                Kind.HEATMAP,
                x=stamps[0],
                y=y,
                agg=(agg or "mean") if y else None,
                grain=WEEKDAY_HOUR,
                filters=filters,
            )

    # Scatter: "a vs b", "relationship between a and b", or two numbers with nothing else
    pair = p.vs[:2]
    if len(pair) < 2 and len(ms) >= 2 and not p.by and not agg and not p.time:
        pair = ms[:2] if chart == Kind.SCATTER or not count else []
    if len(pair) == 2 and chart in (None, Kind.SCATTER):
        # "relationship between a and b" puts a across; "a vs b" puts a up the side.
        x, yy = pair if p.rel else (pair[1], pair[0])
        color = p.color or (cat_dims[0] if cat_dims else None)
        return ChartSpec(Kind.SCATTER, x=x, y=(yy,), color=color, filters=filters + latest)

    # Distributions
    if chart in (Kind.HISTOGRAM, Kind.BOX, Kind.VIOLIN):
        value = m or (numbers[0] if numbers else None)
        if not value:
            return None
        group = cat_dims[0] if cat_dims else None
        if chart == Kind.HISTOGRAM and not (group and _named_distribution(p)):
            return ChartSpec(
                Kind.HISTOGRAM, x=value, color=p.color or group, filters=filters + latest
            )
        kind = Kind.BOX if chart == Kind.HISTOGRAM else chart
        return ChartSpec(kind, x=group, y=(value,), color=p.color, filters=filters + latest)

    if chart == Kind.HEATMAP and len(cat_dims) >= 2:
        return ChartSpec(
            Kind.HEATMAP,
            dims=(cat_dims[0], cat_dims[1]),
            y=y,
            agg=bar_agg(m) if y else None,
            filters=filters + latest,
        )

    if chart in (Kind.TREEMAP, Kind.SUNBURST) or (
        chart is None and len(cat_dims) >= 2 and _nested_pair(df, cat_dims)
    ):
        dims = _nested_pair(df, cat_dims) or tuple(cat_dims[:2])
        if len(dims) < 2:
            groups = categories(df, prof) + prof.by_role(Role.COUNTRY)
            pairs = [(a, b) for a in groups for b in groups if a != b and nested(df, a, b)]
            dims = pairs[0] if pairs else tuple(cat_dims[:1] or groups[:1])
        if not dims:
            return None
        value = m if m and not count else None
        return ChartSpec(
            chart or Kind.TREEMAP,
            dims=dims,
            y=(value,) if value else (),
            agg=bar_agg(value),
            filters=filters + latest,
        )

    # Over time
    date = _pick_date(df, prof, p)
    x_is_date = bool(date and date in p.by + p.dims)
    if chart in (Kind.LINE, Kind.AREA) or (chart is None and date and (p.time or x_is_date)):
        if chart in (Kind.LINE, Kind.AREA) and cat_dims and not p.time and not x_is_date:
            x = cat_dims[0]
            color = p.color or (cat_dims[1] if len(cat_dims) > 1 else None)
        else:
            if not date:
                return None
            x = date
            color = p.color or (cat_dims[0] if cat_dims else None)
        ys = tuple(ms) if len(ms) > 1 and not color else y
        grain = None
        if x == date and pd.api.types.is_datetime64_any_dtype(df[x]):
            grain = p.grain or pick_grain(df[x].dropna(), prof.column(x).has_time)
        if len(ys) > 1:
            line_agg = agg
        elif ys:
            line_agg = agg or default_agg(ys[0])
        else:
            line_agg = None
        return ChartSpec(
            chart or Kind.LINE, x=x, y=ys, color=color, agg=line_agg, grain=grain, filters=filters
        )

    # Categories
    if cat_dims or [d for d in p.by if prof.role(d) == Role.NUMBER]:
        group_by = cat_dims or [d for d in p.by if prof.role(d) == Role.NUMBER]
        x = group_by[0]
        color = p.color or (group_by[1] if len(group_by) > 1 else None)
        if chart == Kind.POLAR or (chart is None and set(words(x)) & DIRECTION_WORDS and y):
            return ChartSpec(
                Kind.POLAR, x=x, y=y, agg=bar_agg(m), color=color, filters=filters + latest
            )
        if chart == Kind.DONUT:
            return ChartSpec(Kind.DONUT, x=x, y=y, agg=bar_agg(m), filters=filters + latest)
        if chart == Kind.HEATMAP and color:
            return ChartSpec(
                Kind.HEATMAP, dims=(x, color), y=y, agg=bar_agg(m), filters=filters + latest
            )
        return ChartSpec(
            Kind.BAR,
            x=x,
            y=y,
            color=color,
            agg=bar_agg(m),
            top=p.top or TOP_BARS,
            others=p.top is None,
            filters=filters + latest,
        )

    # Just a number
    if m:
        if date and chart is None:
            grain = None
            if pd.api.types.is_datetime64_any_dtype(df[date]):
                grain = p.grain or pick_grain(df[date].dropna(), prof.column(date).has_time)
            return ChartSpec(Kind.LINE, x=date, y=(m,), agg=agg or default_agg(m), grain=grain)
        return ChartSpec(Kind.HISTOGRAM, x=m, filters=filters + latest)

    # Only filters ("tip on sunday" without a recognised measure falls here too)
    if p.filters:
        cats = [c for c in categories(df, prof) if c not in {f[0] for f in p.filters}]
        if cats:
            return ChartSpec(Kind.BAR, x=cats[0], top=TOP_BARS, filters=filters)
    return None


def _named_distribution(p: _Parts) -> bool:
    return p.chart == Kind.HISTOGRAM and bool(p.by or p.dims)


def _nested_pair(df: pd.DataFrame, dims: list[str]) -> tuple[str, str] | None:
    if len(dims) < 2:
        return None
    a, b = dims[0], dims[1]
    if nested(df, a, b):
        return (a, b)
    if nested(df, b, a):
        return (b, a)
    return None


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
        parts.append(f"{AGG_PHRASES[spec.agg]} {' and '.join(spec.y)}")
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
    elif k in (Kind.HEATMAP, Kind.TREEMAP, Kind.SUNBURST, Kind.CORR) and spec.dims:
        if k != Kind.CORR:
            parts.append("by " + " and ".join(spec.dims))
    elif k == Kind.CHOROPLETH:
        parts.append(f"for each {spec.x}")
    elif spec.x and k not in (Kind.SCATTER, Kind.SCATTER3D, Kind.HISTOGRAM):
        parts.append(f"grouped by {spec.x}")
    if spec.top and not spec.others and k == Kind.BAR:
        parts.append(f"top {spec.top}" if spec.top > 0 else f"bottom {-spec.top}")
    if spec.color and k != Kind.HEATMAP:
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
    elif k == Kind.HEATMAP and spec.dims:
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

