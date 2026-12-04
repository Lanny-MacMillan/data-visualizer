"""Words the request parser understands, and how request words are matched to names."""

import re
from difflib import SequenceMatcher

from .profile import words
from .spec import Kind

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
    "surface": Kind.SURFACE,
    "treemap": Kind.TREEMAP,
    "sunburst": Kind.SUNBURST,
    "pie": Kind.DONUT, "donut": Kind.DONUT, "share": Kind.DONUT, "proportion": Kind.DONUT,
    "3d": Kind.SCATTER3D,
    "polar": Kind.POLAR, "radar": Kind.POLAR, "compass": Kind.POLAR,
    "map": Kind.MAP, "maps": Kind.MAP,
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
