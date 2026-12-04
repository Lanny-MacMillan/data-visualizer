import numpy as np
import pandas as pd

from data_visualizer.profile import Role, profile


def roles(df: pd.DataFrame) -> dict[str, Role]:
    return {c.name: c.role for c in profile(df).columns}


def test_basic_roles():
    n = 200
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "when": pd.date_range("2024-01-01", periods=n, freq="h"),
            "amount": rng.normal(50, 10, n),
            "region": rng.choice(["North", "South", "East"], n),
            "note": [f"customer said something different {i}" for i in range(n)],
            "empty": [None] * n,
        }
    )
    assert roles(df) == {
        "order_id": Role.ID,
        "when": Role.DATE,
        "amount": Role.NUMBER,
        "region": Role.CATEGORY,
        "note": Role.TEXT,
        "empty": Role.EMPTY,
    }


def test_year_column_is_a_date():
    assert roles(pd.DataFrame({"year": [1952, 1957, 1962] * 3}))["year"] == Role.DATE


def test_few_integer_codes_are_categories():
    df = pd.DataFrame({"species_id": [1, 2, 3] * 10, "size": [1, 2, 3, 4, 5, 6] * 5})
    assert roles(df) == {"species_id": Role.CATEGORY, "size": Role.NUMBER}


def test_lat_lon_and_countries():
    df = pd.DataFrame(
        {
            "centroid_lat": [45.5, 45.6, 45.4],
            "lon": [-73.6, -73.5, -73.7],
            "iso_alpha": ["CAN", "USA", "MEX"],
            "country": ["Canada", "United States", "Mexico"],
        }
    )
    assert roles(df) == {
        "centroid_lat": Role.LAT,
        "lon": Role.LON,
        "iso_alpha": Role.COUNTRY,
        "country": Role.COUNTRY,
    }


def test_latitude_name_with_out_of_range_values_is_just_a_number():
    assert roles(pd.DataFrame({"lat": [100.0, 250.0, 300.0]}))["lat"] == Role.NUMBER


def test_stats():
    df = pd.DataFrame({"x": [1.0, 2, 3, 4, None, 100], "c": ["a", "a", "b", None, "a", "b"]})
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    prof = profile(df)
    x, c = prof.column("x"), prof.column("c")
    assert (x.missing, x.min, x.max, x.outliers) == (1, 1.0, 100.0, 1)
    assert c.top_values == [("a", 4), ("b", 2)]
    assert prof.rows == 7
    assert prof.duplicates == 1


def test_by_role_and_has_time():
    df = pd.DataFrame(
        {
            "day": pd.date_range("2024-01-01", periods=30),
            "stamp": pd.date_range("2024-01-01", periods=30, freq="37min"),
            "v": range(30),
        }
    )
    prof = profile(df)
    assert prof.by_role(Role.DATE) == ["day", "stamp"]
    assert not prof.column("day").has_time
    assert prof.column("stamp").has_time


def test_constant_column_is_flagged():
    prof = profile(pd.DataFrame({"k": ["same"] * 10, "v": range(10)}))
    assert prof.column("k").role == Role.CONSTANT
