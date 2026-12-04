import numpy as np
import pandas as pd
import streamlit as st

from ..profile import Column, Role
from .components import page_header
from .state import Dataset, cached_profile

ROLE_HELP = {
    Role.DATE: "Dates or years",
    Role.NUMBER: "A measurement",
    Role.CATEGORY: "A small set of labels",
    Role.COUNTRY: "Country names or codes",
    Role.LAT: "Latitude",
    Role.LON: "Longitude",
    Role.ID: "A unique ID, not charted",
    Role.TEXT: "Free text, not charted",
    Role.CONSTANT: "One value everywhere, not charted",
    Role.EMPTY: "Empty",
}


def shape(df: pd.DataFrame, col: Column) -> list[float]:
    """Small distribution for the table: a histogram for numbers, top counts otherwise."""
    s = df[col.name].dropna()
    if s.empty:
        return []
    if col.role in (Role.NUMBER, Role.LAT, Role.LON):
        counts, _ = np.histogram(s.astype(float), bins=16)
        return counts.astype(float).tolist()
    if col.role == Role.DATE and pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.to_period("M").value_counts().sort_index().astype(float).tolist()[-36:]
    return [float(n) for _, n in col.top_values]


def fmt(value, role: Role) -> str:
    """Short, readable numbers: 60K, 1.32B, 23.6. Years stay as years."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, pd.Timestamp):
        return f"{value:%b %Y}"
    if role == Role.DATE:
        return str(int(value))
    if isinstance(value, float | int):
        size = abs(value)
        for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if size >= limit:
                return f"{value / limit:.3g}{suffix}"
        return f"{value:.4g}"
    return str(value)


def preview(df: pd.DataFrame, rows: int = 500) -> pd.DataFrame:
    """First rows, with dates that have no time shown as plain dates."""
    head = df.head(rows).copy()
    for col in head.columns:
        s = head[col]
        if (
            pd.api.types.is_datetime64_any_dtype(s)
            and (s.dropna() == s.dropna().dt.normalize()).all()
        ):
            head[col] = s.dt.date
    return head


def render(ds: Dataset) -> None:
    prof = cached_profile(ds.id, ds.df)
    page_header(
        "Profile",
        "What's in the data",
        "How each column was read, and the checks that decide which charts it can go in.",
    )
    missing = sum(c.missing for c in prof.columns)
    tiles = st.columns(4)
    tiles[0].metric("Rows", f"{prof.rows:,}")
    tiles[1].metric("Columns", len(prof.columns))
    tiles[2].metric("Duplicate rows", f"{prof.duplicates:,}")
    tiles[3].metric("Missing cells", f"{missing:,}")

    if ds.notes:
        st.markdown("### Cleaned up on load")
        for note in ds.notes:
            st.markdown(f"- {note}")

    st.markdown("### Columns")
    table = pd.DataFrame(
        [
            {
                "Column": c.name,
                "Read as": c.role.value,
                "Missing": c.missing / max(prof.rows, 1),
                "Distinct": c.distinct,
                "Min": fmt(c.min, c.role),
                "Max": fmt(c.max, c.role),
                "Average": fmt(c.mean, c.role) if c.role != Role.DATE else "",
                "Outliers": f"{c.outliers:,}" if c.role == Role.NUMBER else "",
                "Shape": shape(ds.df, c),
                "Most common": ", ".join(str(v) for v, _ in c.top_values[:3]),
            }
            for c in prof.columns
        ]
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Missing": st.column_config.ProgressColumn(
                "Missing", format="percent", min_value=0, max_value=1
            ),
            "Shape": st.column_config.BarChartColumn("Shape", y_min=0),
            "Read as": st.column_config.TextColumn(
                "Read as", help="; ".join(f"{r.value}: {h}" for r, h in ROLE_HELP.items())
            ),
            "Outliers": st.column_config.TextColumn(
                "Outliers", help="Values more than 1.5 × the middle half's range outside it"
            ),
        },
    )

    skipped = [
        c.name for c in prof.columns if c.role in (Role.ID, Role.TEXT, Role.CONSTANT, Role.EMPTY)
    ]
    if skipped:
        st.caption(
            "Not charted: " + ", ".join(skipped) + ". IDs, free text, single-value and empty "
            "columns don't say anything on a chart."
        )

    st.markdown("### First rows")
    st.dataframe(preview(ds.df), width="stretch", hide_index=True)
    st.download_button(
        "Download the cleaned data as CSV",
        ds.df.to_csv(index=False),
        file_name="cleaned.csv",
        mime="text/csv",
        icon=":material/download:",
    )
