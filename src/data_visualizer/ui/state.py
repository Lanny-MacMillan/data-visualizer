"""The dataset everyone is looking at, and cached work done on it."""

import hashlib
from dataclasses import dataclass, field
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..codegen import load_line, to_code
from ..load import LoadError, excel_sheets, read_table
from ..profile import Profile, profile
from ..render import figure
from ..samples import DEFAULT, SAMPLES, load_sample
from ..spec import ChartSpec
from ..suggest import suggest

ACCEPTED = ["csv", "tsv", "txt", "xlsx", "parquet", "json"]


@dataclass
class Dataset:
    id: str
    title: str
    df: pd.DataFrame
    load_code: str
    blurb: str = ""
    credit: str = ""
    url: str = ""
    notes: list[str] = field(default_factory=list)
    uploaded: bool = False


@st.cache_data(max_entries=8, ttl=3600, show_spinner=False)
def _read_upload(dataset_id: str, _data: bytes, name: str, sheet: str | None) -> pd.DataFrame:
    # Kept in memory only, keyed by a hash of the file. Nothing is written to disk.
    return read_table(_data, name, sheet)


@st.cache_data(max_entries=16, show_spinner=False)
def cached_profile(dataset_id: str, _df: pd.DataFrame) -> Profile:
    return profile(_df)


@st.cache_data(max_entries=16, show_spinner=False)
def cached_suggestions(dataset_id: str, _df: pd.DataFrame) -> list[ChartSpec]:
    return suggest(_df, cached_profile(dataset_id, _df))


@st.cache_data(max_entries=256, show_spinner=False)
def cached_figure(dataset_id: str, spec: ChartSpec, _df: pd.DataFrame) -> go.Figure:
    return figure(_df, spec)


@st.cache_data(max_entries=256, show_spinner=False)
def cached_code(dataset_id: str, spec: ChartSpec, load: str, _df: pd.DataFrame) -> str:
    return to_code(_df, spec, load)


def sample_dataset(key: str) -> Dataset:
    s = SAMPLES[key]
    df = load_sample(key)
    return Dataset(
        id=f"sample:{key}",
        title=s.title,
        df=df,
        load_code=s.load_code,
        blurb=s.blurb,
        credit=s.credit,
        url=s.url,
        notes=df.attrs.get("notes", []),
    )


def upload_dataset(file, sheet: str | None) -> Dataset:
    data = file.getvalue()
    digest = hashlib.sha1(data).hexdigest()[:12]
    dataset_id = f"upload:{digest}:{sheet or ''}"
    df = _read_upload(dataset_id, data, file.name, sheet)
    load = load_line(file.name)
    if df.attrs.get("notes"):
        load += "  # the app also tidies the file on load, see Profile"
    rows = f"{len(df):,} rows, {len(df.columns)} columns"
    return Dataset(
        id=dataset_id,
        title=file.name,
        df=df,
        load_code=load,
        blurb=rows,
        notes=df.attrs.get("notes", []),
        uploaded=True,
    )


def sidebar() -> Dataset | None:
    """The chosen dataset, or None while Upload is picked and no file is in yet."""
    with st.sidebar:
        st.markdown(
            '<div class="brand">Chart My Data</div>'
            '<div class="subbrand">Data Visualizer</div>'
            '<div class="tagline">Drop in a table, get the right charts.</div>',
            unsafe_allow_html=True,
        )
        source = st.segmented_control(
            "Data", ["Samples", "Upload"], default="Samples", key="source", width="stretch"
        )
        dataset = None
        if source == "Upload":
            file = st.file_uploader(
                "CSV, Excel, Parquet or JSON, up to 50 MB",
                type=ACCEPTED,
                key="upload",
            )
            st.caption("Files stay in memory for this visit only. Nothing is saved.")
            if file is not None:
                sheet = None
                if file.name.lower().endswith(".xlsx"):
                    sheets = excel_sheets(file.getvalue())
                    if len(sheets) > 1:
                        sheet = st.selectbox("Sheet", sheets)
                try:
                    dataset = upload_dataset(file, sheet)
                except LoadError as err:
                    st.error(str(err))
        if source != "Upload":
            keys = list(SAMPLES)
            if "sample" not in st.session_state:
                # ?sample=taxi opens that dataset, so links can point at one.
                linked = st.query_params.get("sample")
                st.session_state["sample"] = linked if linked in SAMPLES else DEFAULT
            key = st.selectbox(
                "Sample dataset",
                keys,
                format_func=lambda k: SAMPLES[k].title,
                key="sample",
            )
            dataset = sample_dataset(key)
            st.query_params["sample"] = key

        if dataset is not None:
            with st.container(key="dataset-info"):
                st.markdown(f"**{dataset.title}**")
                if dataset.blurb:
                    st.caption(dataset.blurb)
                if dataset.credit:
                    st.markdown(
                        f'<div class="source">Source: <a href="{escape(dataset.url)}" '
                        f'target="_blank">{escape(dataset.credit)}</a></div>',
                        unsafe_allow_html=True,
                    )
        # Pinned to the bottom of the sidebar by the theme CSS.
        with st.container(key="sidebar-footer"):
            st.caption(
                "Built in Python with pandas, Plotly and Streamlit. "
                "[Source on GitHub](https://github.com/Lanny-MacMillan/data-visualizer)"
            )
    if dataset is None:
        return None
    if st.session_state.get("dataset_id") != dataset.id:
        # A new dataset makes old requests and builder settings meaningless.
        st.session_state.pop("build_spec", None)
        st.session_state["dataset_id"] = dataset.id
    return dataset
