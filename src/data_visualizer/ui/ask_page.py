import streamlit as st

from ..ask import ask, describe, examples
from .components import chart_card, grid, page_header
from .state import Dataset, cached_profile


def _use_example() -> None:
    picked = st.session_state.get("example_pick")
    if picked:
        st.session_state["question"] = picked


def render(ds: Dataset) -> None:
    prof = cached_profile(ds.id, ds.df)
    ideas = examples(ds.df, prof)
    page_header(
        "Ask",
        "Describe the chart you want",
        "Plain English, read by a small parser written in Python. No AI service involved. "
        "Try averages, totals, “by”, “vs”, “over time”, “top 10”, a year, or a value to filter on.",
    )
    if "question" not in st.session_state and ideas:
        st.session_state["question"] = ideas[0]
    st.text_input(
        "Request",
        key="question",
        placeholder=f"e.g. {ideas[0]}" if ideas else "e.g. average price by region",
        label_visibility="collapsed",
    )
    st.pills(
        "Examples",
        ideas,
        key="example_pick",
        on_change=_use_example,
        label_visibility="collapsed",
    )

    text = st.session_state.get("question", "")
    if not text.strip():
        st.caption("Pick an example above or type your own.")
        return
    answer = ask(text, ds.df, prof)
    if answer.spec is None:
        st.warning(answer.message)
        return

    st.markdown(
        f'<div class="read-as"><span>Read as</span>{answer.read_as}</div>', unsafe_allow_html=True
    )
    if answer.ignored:
        st.caption("Didn't use: " + ", ".join(f"“{w}”" for w in answer.ignored))
    chart_card(ds, answer.spec, key="ask-main", reason="")
    if answer.alternatives:
        st.markdown("### Other ways to see this")
        grid(ds, [a.with_(reason=describe(a)) for a in answer.alternatives], prefix="ask-alt")
