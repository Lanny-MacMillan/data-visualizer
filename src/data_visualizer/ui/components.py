"""Pieces shared by the pages: chart cards and stat tiles."""

import re

import streamlit as st

from ..render import title_for
from ..spec import KIND_NAMES, SAMPLE_ROWS, ChartSpec, Kind
from .state import Dataset, cached_code, cached_figure

POINT_KINDS = {Kind.SCATTER, Kind.SCATTER3D, Kind.MAP}

PLOT_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "chart"


@st.dialog("Code", width="large")
def show_code(title: str, code: str) -> None:
    """The chart's code in a centered window that's the same size for every chart."""
    st.caption(title)
    st.code(code, language="python", height=520)


def chart_card(
    ds: Dataset, spec: ChartSpec, key: str, reason: str | None = None, editable: bool = True
) -> None:
    """A chart with its reason, its code, an HTML download and a link to the builder."""
    with st.container(border=True):
        st.markdown(
            f'<span class="kind">{KIND_NAMES[spec.kind]}</span>'
            f'<span class="reason">{reason if reason is not None else spec.reason}</span>',
            unsafe_allow_html=True,
        )
        try:
            fig = cached_figure(ds.id, spec, ds.df)
        except Exception as err:  # a chart that can't be drawn shouldn't take the page down
            st.warning(f"This chart couldn't be drawn: {err}")
            return
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=f"fig-{key}")
        if len(ds.df) > SAMPLE_ROWS and spec.kind in POINT_KINDS:
            st.caption(f"Showing a random {SAMPLE_ROWS:,} of {len(ds.df):,} rows.")
        with st.container(horizontal=True, gap="small"):
            if st.button("Code", icon=":material/code:", key=f"code-{key}"):
                show_code(title_for(spec), cached_code(ds.id, spec, ds.load_code, ds.df))
            st.download_button(
                "HTML",
                fig.to_html(include_plotlyjs="cdn", full_html=True),
                file_name=f"{slug(title_for(spec))}.html",
                mime="text/html",
                icon=":material/download:",
                key=f"dl-{key}",
                help="Download this chart as an interactive web page",
            )
            edit = editable and st.button(
                "Edit", icon=":material/tune:", key=f"edit-{key}", help="Open in Build"
            )
            if edit:
                for k in [k for k in st.session_state if str(k).startswith("b-")]:
                    del st.session_state[k]
                st.session_state["build_spec"] = spec
                st.switch_page(st.session_state["pages"]["build"])


def grid(ds: Dataset, specs: list[ChartSpec], prefix: str, columns: int = 2) -> None:
    for start in range(0, len(specs), columns):
        cols = st.columns(columns)
        for offset, spec in enumerate(specs[start : start + columns]):
            with cols[offset]:
                chart_card(ds, spec, key=f"{prefix}-{start + offset}")


def page_header(eyebrow: str, title: str, text: str = "") -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f"## {title}")
    if text:
        st.markdown(f'<p class="lede">{text}</p>', unsafe_allow_html=True)
