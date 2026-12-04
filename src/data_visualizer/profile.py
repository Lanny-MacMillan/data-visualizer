"""Work out what each column is, so the right charts can be picked for it."""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache
from importlib import resources
from typing import Any

import pandas as pd


class Role(StrEnum):
    DATE = "date"
    NUMBER = "number"
    CATEGORY = "category"
    COUNTRY = "country"
    LAT = "latitude"
    LON = "longitude"
    ID = "id"
    TEXT = "text"
    CONSTANT = "constant"
    EMPTY = "empty"


# Roles that can go on a chart's axes. IDs, free text, constants and empty columns can't.
CHARTABLE = {Role.DATE, Role.NUMBER, Role.CATEGORY, Role.COUNTRY, Role.LAT, Role.LON}

MAX_CATEGORIES = 30


@dataclass
class Column:
    name: str
    role: Role
    dtype: str
    missing: int
    distinct: int
    min: Any = None
    max: Any = None
    mean: float | None = None
    outliers: int = 0
    top_values: list[tuple[Any, int]] = field(default_factory=list)
    has_time: bool = False


@dataclass
class Profile:
    rows: int
    columns: list[Column]
    duplicates: int

    def column(self, name: str) -> Column:
        return next(c for c in self.columns if c.name == name)

    def by_role(self, *roles: Role) -> list[str]:
        return [c.name for c in self.columns if c.role in roles]

    def role(self, name: str) -> Role:
        return self.column(name).role


def words(name: str) -> list[str]:
    """'centroidLat' / 'centroid_lat' / 'Centroid Lat' -> ['centroid', 'lat']."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return [w for w in re.split(r"[^a-zA-Z0-9]+", spaced.lower()) if w]


@cache
def country_names() -> frozenset[str]:
    path = resources.files("data_visualizer") / "data" / "countries.csv"
    with path.open() as f:
        table = pd.read_csv(f, keep_default_na=False)
    return frozenset(table["iso3"].str.lower()) | frozenset(table["name"].str.lower())


def is_integral(s: pd.Series) -> bool:
    return pd.api.types.is_integer_dtype(s) or bool((s % 1 == 0).all())


def classify(name: str, s: pd.Series) -> Role:
    present = s.dropna()
    if present.empty:
        return Role.EMPTY
    distinct = present.nunique()
    if distinct == 1:
        return Role.CONSTANT
    if pd.api.types.is_datetime64_any_dtype(s):
        return Role.DATE
    tokens = set(words(name))
    if pd.api.types.is_bool_dtype(s):
        return Role.CATEGORY
    if pd.api.types.is_numeric_dtype(s):
        integral = is_integral(present)
        if tokens & {"year", "yr"} and integral and present.between(1800, 2100).all():
            return Role.DATE
        if tokens & {"lat", "latitude"} and present.between(-90, 90).all():
            return Role.LAT
        if tokens & {"lon", "lng", "long", "longitude"} and present.between(-180, 180).all():
            return Role.LON
        id_like = bool(tokens & {"id", "key", "index", "code", "iso"})
        if integral and id_like:
            return Role.CATEGORY if distinct <= MAX_CATEGORIES else Role.ID
        return Role.NUMBER

    values = present.astype(str)
    unique = pd.Series(values.unique()).str.strip().str.lower()
    if distinct >= 2 and unique.isin(country_names()).mean() >= 0.8:
        return Role.COUNTRY
    short = values.str.len().mean() < 40
    if distinct <= MAX_CATEGORIES or (distinct <= 0.5 * len(present) and short):
        return Role.CATEGORY
    return Role.TEXT


def describe(name: str, s: pd.Series) -> Column:
    present = s.dropna()
    role = classify(name, s)
    col = Column(
        name=name,
        role=role,
        dtype=str(s.dtype),
        missing=int(s.isna().sum()),
        distinct=int(present.nunique()),
    )
    if present.empty:
        return col
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        col.min, col.max, col.mean = (
            float(present.min()),
            float(present.max()),
            float(present.mean()),
        )
        q1, q3 = present.quantile([0.25, 0.75])
        spread = 1.5 * (q3 - q1)
        col.outliers = int(((present < q1 - spread) | (present > q3 + spread)).sum())
    elif pd.api.types.is_datetime64_any_dtype(s):
        col.min, col.max = present.min(), present.max()
        col.has_time = bool((present != present.dt.normalize()).any())
    if role in (Role.CATEGORY, Role.COUNTRY, Role.TEXT, Role.CONSTANT):
        counts = present.value_counts().head(5)
        col.top_values = [(k, int(v)) for k, v in counts.items()]
    return col


def profile(df: pd.DataFrame) -> Profile:
    return Profile(
        rows=len(df),
        columns=[describe(str(c), df[c]) for c in df.columns],
        duplicates=int(df.duplicated().sum()),
    )
