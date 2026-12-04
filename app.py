"""Data Visualizer: drop in a table, get the right charts."""

import streamlit as st

from data_visualizer import theme
from data_visualizer.ui import ask_page, build, explore, profile_page
from data_visualizer.ui.state import sidebar

st.set_page_config(page_title="Data Visualizer", page_icon=":material/insights:", layout="wide")
theme.register()
st.markdown(theme.CSS, unsafe_allow_html=True)

dataset = sidebar()

pages = {
    "explore": st.Page(
        lambda: explore.render(dataset),
        title="Explore",
        icon=":material/dashboard:",
        default=True,
    ),
    "ask": st.Page(
        lambda: ask_page.render(dataset), title="Ask", icon=":material/chat:", url_path="ask"
    ),
    "build": st.Page(
        lambda: build.render(dataset), title="Build", icon=":material/tune:", url_path="build"
    ),
    "profile": st.Page(
        lambda: profile_page.render(dataset),
        title="Profile",
        icon=":material/table_chart:",
        url_path="profile",
    ),
}
st.session_state["pages"] = pages
st.navigation(list(pages.values()), position="top").run()
