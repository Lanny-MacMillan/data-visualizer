"""Pick good charts for a table from its profile.

Each rule looks for a combination of column roles and proposes a chart with a
score and a plain reason. The best are picked with a cap per chart type, so the
gallery shows different views rather than eight bar charts.
"""

from itertools import combinations

import pandas as pd

from .profile import Profile, Role, words
from .spec import WEEKDAY_HOUR, ChartSpec, Kind, phrase, pretty

# Names that mean "add these up" rather than "average these".
_SUM_WORDS = """
    count counts trips sales revenue amount total qty quantity units orders visits
    hours pop population volume cases deaths spend spending sold downloads views clicks
    frequency fare sum
"""
SUM_WORDS = set(_SUM_WORDS.split())
MEAN_WORDS = {"avg", "average", "mean", "median", "rate", "pct", "percent", "ratio", "per"}
MONEY_WORDS = {"revenue", "sales", "amount", "spend", "spending", "profit", "income"}
DIRECTION_WORDS = {"direction", "wind", "heading", "bearing", "angle", "compass"}
TOP_BARS = 15
MAX_DONUT = 6
PER_KIND = 2


def default_agg(name: str) -> str:
    tokens = set(words(name))
    if tokens & MEAN_WORDS:
        return "mean"
    return "sum" if tokens & SUM_WORDS else "mean"


def pick_grain(dates: pd.Series, has_time: bool) -> str:
    """The finest period that gives a readable line.

    One row per date keeps its own spacing (up to 800 points). Many rows per date,
    like individual orders, roll up until each point averages a few rows, so the
    line shows a trend instead of noise.
    """
    grains = (["h"] if has_time else []) + ["D", "W", "M", "Q", "Y"]
    for grain in grains:
        periods = dates.dt.to_period(grain).nunique()
        if periods > 800:
            continue
        if dates.is_unique or len(dates) / periods >= 3:
            return grain
    return "Y"


def measures(prof: Profile) -> list[str]:
    """Numbers, most likely to be "the" measure first: money, then other totals."""
    numbers = prof.by_role(Role.NUMBER)
    return sorted(numbers, key=lambda n: (default_agg(n) != "sum", not set(words(n)) & MONEY_WORDS))


def discrete(df: pd.DataFrame, prof: Profile) -> list[str]:
    """Whole-number columns with a handful of values (party size, hour, rating) work as groups."""
    out = []
    for name in prof.by_role(Role.NUMBER):
        s = df[name].dropna()
        if 3 <= s.nunique() <= 31 and (s % 1 == 0).all():
            out.append(name)
    return out


def categories(df: pd.DataFrame, prof: Profile) -> list[str]:
    """Categories, most chartable first, skipping ones that just relabel another
    (like species and species_id)."""
    cats = sorted(prof.by_role(Role.CATEGORY), key=lambda c: abs(prof.column(c).distinct - 6))
    kept: list[str] = []
    for c in sorted(cats, key=lambda c: pd.api.types.is_numeric_dtype(df[c])):
        if not any(same_groups(df, c, k) for k in kept):
            kept.append(c)
    return [c for c in cats if c in kept]


def same_groups(df: pd.DataFrame, a: str, b: str) -> bool:
    pairs = df[[a, b]].dropna().drop_duplicates()
    return len(pairs) == pairs[a].nunique() == pairs[b].nunique()


def latest_period(df: pd.DataFrame, prof: Profile) -> tuple[tuple[str, str, int], ...]:
    """For panel data (one row per entity per year), non-time charts use the latest year.

    Adding up population across every year of Gapminder would be meaningless.
    """
    for date in prof.by_role(Role.DATE):
        if df[date].nunique() < 2:
            continue
        for entity in prof.by_role(Role.CATEGORY, Role.COUNTRY):
            if not df.duplicated([entity, date]).any() and df[entity].nunique() > 1:
                year = df[date].dt.year.max() if hasattr(df[date], "dt") else df[date].max()
                return ((date, "year", int(year)),)
    return ()


def nested(df: pd.DataFrame, parent: str, child: str) -> bool:
    return df[child].nunique() > df[parent].nunique() and (
        df.dropna(subset=[parent, child]).groupby(child)[parent].nunique().max() == 1
    )


def candidates(df: pd.DataFrame, prof: Profile) -> list[tuple[float, ChartSpec]]:
    out: list[tuple[float, ChartSpec]] = []
    nums, cats = measures(prof), categories(df, prof)
    dates = prof.by_role(Role.DATE)
    m = nums[0] if nums else None
    # Averages read better than totals for spreads and distributions.
    spread = next((n for n in nums if default_agg(n) == "mean"), m)
    latest = latest_period(df, prof)
    when = f" in {latest[0][2]}, the latest year" if latest else ""

    def add(score: float, spec: ChartSpec) -> None:
        out.append((score, spec))

    for date in dates[:1]:
        col = prof.column(date)
        is_dt = pd.api.types.is_datetime64_any_dtype(df[date])
        grain = pick_grain(df[date].dropna(), col.has_time) if is_dt else None
        same_scale = len(nums) >= 2 and len(nums) <= 8 and not latest
        wide = same_scale and len({default_agg(n) for n in nums}) == 1 and _similar_scale(df, nums)
        if wide:
            add(
                92,
                ChartSpec(
                    Kind.LINE,
                    x=date,
                    y=tuple(nums),
                    grain=grain,
                    reason=f"{len(nums)} numbers on the same dates: compare them over time",
                ),
            )
        if m and not wide:
            agg = default_agg(m)
            if cats and latest:
                c = cats[0]
                add(
                    90,
                    ChartSpec(
                        Kind.LINE,
                        x=date,
                        y=(m,),
                        color=c,
                        agg="mean" if agg == "mean" else "sum",
                        reason=f"{pretty(m)} over time for each {phrase(c)}",
                    ),
                )
            else:
                add(
                    90,
                    ChartSpec(
                        Kind.LINE,
                        x=date,
                        y=(m,),
                        agg=agg,
                        grain=grain,
                        reason=f"Dates and a number: how {phrase(m)} changes over time",
                    ),
                )
        elif not m:
            add(70, ChartSpec(Kind.LINE, x=date, grain=grain, reason="Rows per period over time"))
        if is_dt and col.has_time:
            add(
                86,
                ChartSpec(
                    Kind.HEATMAP,
                    x=date,
                    y=(m,) if m else (),
                    agg="mean" if m else None,
                    grain=WEEKDAY_HOUR,
                    reason="Timestamps with hours: spot the busy times of the week",
                ),
            )
            add(
                84,
                ChartSpec(
                    Kind.SURFACE,
                    x=date,
                    y=(m,) if m else (),
                    agg="mean" if m else None,
                    grain=WEEKDAY_HOUR,
                    reason="The same week as a 3D surface: drag to rotate",
                ),
            )

    lat, lon = prof.by_role(Role.LAT), prof.by_role(Role.LON)
    if lat and lon:
        add(
            95,
            ChartSpec(
                Kind.MAP,
                dims=(lat[0], lon[0]),
                color=m,
                size=m if m and (df[m] >= 0).all() else None,
                reason="Latitude and longitude columns: plot each row on a map",
            ),
        )

    for country in prof.by_role(Role.COUNTRY)[:1]:
        # A rate like life expectancy makes a better map than a total like population,
        # which only lights up the biggest countries.
        value = spread
        if value:
            add(
                93,
                ChartSpec(
                    Kind.CHOROPLETH,
                    x=country,
                    y=(value,),
                    agg=default_agg(value),
                    filters=latest,
                    reason=f"Country names: {phrase(value)} on a world map{when}",
                ),
            )

    for c in cats[:2]:
        tokens = set(words(c))
        if tokens & DIRECTION_WORDS and m:
            other = next((x for x in cats if x != c), None)
            add(
                88,
                ChartSpec(
                    Kind.POLAR,
                    x=c,
                    y=(m,),
                    agg="sum",
                    color=other,
                    reason=f"{pretty(c)} is a compass direction: show it around a circle",
                ),
            )
            continue
        distinct = prof.column(c).distinct
        if m:
            agg = default_agg(m)
            add(
                80 if c == cats[0] else 72,
                ChartSpec(
                    Kind.BAR,
                    x=c,
                    y=(m,),
                    agg=agg,
                    top=TOP_BARS,
                    filters=latest,
                    reason=f"A category and a number: compare {phrase(m)} across {phrase(c)}{when}",
                ),
            )
            if agg == "sum" and distinct <= MAX_DONUT:
                add(
                    58,
                    ChartSpec(
                        Kind.DONUT,
                        x=c,
                        y=(m,),
                        agg="sum",
                        filters=latest,
                        reason=f"Only {distinct} groups: each one's share of the total",
                    ),
                )
        else:
            add(
                70,
                ChartSpec(Kind.BAR, x=c, top=TOP_BARS, reason="How many rows fall in each group"),
            )
            if distinct <= MAX_DONUT:
                add(
                    55,
                    ChartSpec(Kind.DONUT, x=c, reason=f"Only {distinct} groups: each one's share"),
                )

    if len(nums) >= 2:
        corr = df[nums].corr().abs()
        pairs = sorted(combinations(nums, 2), key=lambda p: -_safe(corr.loc[p]))
        x, y = pairs[0]
        r = df[x].corr(df[y])
        color = next((c for c in cats if prof.column(c).distinct <= 8), None)
        size = next(
            (
                n
                for n in nums
                if n not in (x, y) and default_agg(n) == "sum" and (df[n].dropna() >= 0).all()
            ),
            None,
        )
        if abs(_safe(r)) >= 0.2:
            add(
                60 + 30 * abs(_safe(r)),
                ChartSpec(
                    Kind.SCATTER,
                    x=x,
                    y=(y,),
                    color=color,
                    size=size,
                    filters=latest,
                    reason=f"The two most related numbers (r = {_safe(r):.2f})",
                ),
            )
        if len(nums) >= 3:
            z = next(n for n in nums if n not in (x, y))
            add(
                62,
                ChartSpec(
                    Kind.SCATTER3D,
                    x=x,
                    y=(y,),
                    z=z,
                    color=color,
                    filters=latest,
                    reason="Three numbers at once: drag to rotate",
                ),
            )
            add(
                66 + min(len(nums), 8),
                ChartSpec(
                    Kind.CORR,
                    dims=tuple(nums[:12]),
                    reason=f"{len(nums)} numbers: which ones rise and fall together",
                ),
            )

    if spread:
        add(
            50,
            ChartSpec(
                Kind.HISTOGRAM,
                x=spread,
                filters=latest,
                reason=f"How {phrase(spread)} is spread out",
            ),
        )
        small = [c for c in cats if 2 <= prof.column(c).distinct <= 15]
        if small:
            c = small[0]
            add(
                64,
                ChartSpec(
                    Kind.BOX,
                    x=c,
                    y=(spread,),
                    filters=latest,
                    reason=f"The spread of {phrase(spread)} within each "
                    f"{phrase(c)}, outliers included",
                ),
            )

    for d in discrete(df, prof)[:1]:
        value = next((n for n in nums if n != d), None)
        if value:
            add(
                66,
                ChartSpec(
                    Kind.BAR,
                    x=d,
                    y=(value,),
                    agg=default_agg(value),
                    filters=latest,
                    reason=f"{pretty(d)} has only {df[d].nunique()} values: "
                    f"compare {phrase(value)} across them",
                ),
            )

    groups = cats + prof.by_role(Role.COUNTRY)
    for parent, child in combinations(groups, 2):
        if nested(df, parent, child) or nested(df, child, parent):
            top, leaf = (parent, child) if nested(df, parent, child) else (child, parent)
            value = (m,) if m and default_agg(m) == "sum" else ()
            add(
                76,
                ChartSpec(
                    Kind.TREEMAP,
                    dims=(top, leaf),
                    y=value,
                    agg="sum" if value else None,
                    filters=latest,
                    reason=f"Each {phrase(leaf)} belongs to one {phrase(top)}: show the hierarchy",
                ),
            )
            break
    else:
        if len(cats) >= 2:
            a, b = cats[0], cats[1]
            total = nums[0] if nums and default_agg(nums[0]) == "sum" else None
            reason = (
                f"Two categories: {phrase(total)} for each pair"
                if total
                else "Two categories: how often each pair shows up"
            )
            add(
                62,
                ChartSpec(
                    Kind.HEATMAP,
                    dims=(a, b),
                    y=(total,) if total else (),
                    agg="sum" if total else None,
                    reason=reason,
                ),
            )
    return out


def _safe(value) -> float:
    return 0.0 if pd.isna(value) else float(value)


def _similar_scale(df: pd.DataFrame, cols: list[str]) -> bool:
    """Lines that share an axis are only readable when their sizes are comparable."""
    medians = df[cols].abs().median()
    return bool(medians.min() > 0 and medians.max() / medians.min() <= 20)


def suggest(df: pd.DataFrame, prof: Profile, limit: int = 8) -> list[ChartSpec]:
    picked: list[ChartSpec] = []
    per_kind: dict[Kind, int] = {}
    for _, spec in sorted(candidates(df, prof), key=lambda c: -c[0]):
        if spec in picked or per_kind.get(spec.kind, 0) >= PER_KIND:
            continue
        picked.append(spec)
        per_kind[spec.kind] = per_kind.get(spec.kind, 0) + 1
        if len(picked) == limit:
            break
    return picked
