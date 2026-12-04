import pandas as pd
import streamlit as st

from ..profile import Role
from .components import grid, page_header
from .state import Dataset, cached_profile, cached_suggestions


def date_span(ds: Dataset, dates: list[str]) -> str:
    if not dates:
        return "None"
    s = ds.df[dates[0]].dropna()
    if pd.api.types.is_datetime64_any_dtype(s):
        return f"{s.min():%b %Y} to {s.max():%b %Y}"
    return f"{s.min()} to {s.max()}"


def render(ds: Dataset) -> None:
    prof = cached_profile(ds.id, ds.df)
    page_header(
        "Explore",
        ds.title,
        "Charts picked for this data from what's in each column. "
        "Each one says why it was picked and shows the Python that draws it.",
    )
    missing = sum(c.missing for c in prof.columns) / max(1, prof.rows * len(prof.columns))
    tiles = st.columns(4)
    tiles[0].metric("Rows", f"{prof.rows:,}")
    tiles[1].metric("Columns", len(prof.columns))
    tiles[2].metric("Time span", date_span(ds, prof.by_role(Role.DATE)))
    tiles[3].metric("Missing cells", f"{missing:.1%}")

    if ds.notes:
        with st.expander(
            f"Cleaned up on load: {len(ds.notes)} fixes", icon=":material/cleaning_services:"
        ):
            for note in ds.notes:
                st.markdown(f"- {note}")

    specs = cached_suggestions(ds.id, ds.df)
    st.markdown("### Suggested charts")
    if not specs:
        st.info("No charts fit this data. It needs at least one number, category or date column.")
        return
    grid(ds, specs, prefix="explore")
