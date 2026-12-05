"""Data Visualizer: drop in a table, get the right charts."""

import streamlit as st

from data_visualizer import theme
from data_visualizer.ui import ask_page, build, explore, profile_page
from data_visualizer.ui.state import sidebar

st.set_page_config(page_title="Data Visualizer", page_icon=":material/insights:", layout="wide")
theme.register()
st.markdown(theme.CSS, unsafe_allow_html=True)

dataset = sidebar()


def waiting_for_upload() -> None:
    st.markdown('<div class="eyebrow">Upload</div>', unsafe_allow_html=True)
    st.markdown("## Drop in a file to start")
    st.markdown(
        '<p class="lede">Use the upload box on the left: CSV, Excel, Parquet or JSON. '
        "Or switch back to Samples to try a built-in dataset.</p>",
        unsafe_allow_html=True,
    )


def page(render):
    return waiting_for_upload if dataset is None else lambda: render(dataset)


pages = {
    "explore": st.Page(
        page(explore.render),
        title="Explore",
        icon=":material/dashboard:",
        default=True,
    ),
    "ask": st.Page(page(ask_page.render), title="Ask", icon=":material/chat:", url_path="ask"),
    "build": st.Page(page(build.render), title="Build", icon=":material/tune:", url_path="build"),
    "profile": st.Page(
        page(profile_page.render),
        title="Profile",
        icon=":material/table_chart:",
        url_path="profile",
    ),
}
st.session_state["pages"] = pages
st.navigation(list(pages.values()), position="top").run()
