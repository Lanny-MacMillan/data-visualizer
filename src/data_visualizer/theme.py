"""Dark theme shared by the Streamlit page and Plotly charts."""

import plotly.graph_objects as go
import plotly.io as pio

COLORS = {
    "bg": "#08090B",
    "surface": "#0F1013",
    "subtle": "#17181C",
    "border": "#1F2126",
    "grid": "#1A1C21",
    "text": "#ECEDEF",
    "muted": "#8A8F98",
    "faint": "#5C616B",
    "accent": "#3B82F6",
    "warm": "#F59E0B",
    "good": "#56D364",
    "bad": "#F47067",
}

# Sequential blue scale used for heatmaps, surfaces and color bars.
SCALE = [
    [0.0, "#0B1220"],
    [0.3, "#14305F"],
    [0.65, "#2563EB"],
    [0.85, "#60A5FA"],
    [1.0, "#DBEAFE"],
]

# Categorical colors for series (blue first, then warm, teal, violet).
SERIES = ["#3B82F6", "#F59E0B", "#14B8A6", "#A78BFA", "#F47067", "#8A8F98"]

FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');
html, body, .stApp {{ font-feature-settings: 'tnum' 1, 'cv11' 1; }}
.block-container {{ padding-top: 4.2rem; max-width: 1360px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; font-weight: 600 !important; }}
h1 {{ font-size: 1.5rem !important; }}
h2 {{ font-size: 1.45rem !important; }}
h3 {{ font-size: 1rem !important; }}
[data-testid="stMetric"] {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 10px;
    padding: 14px 16px;
}}
[data-testid="stMetricLabel"] p {{ color: {COLORS["muted"]}; font-size: 0.8rem; }}
[data-testid="stMetricValue"] {{ font-size: 1.6rem; font-weight: 600; letter-spacing: -0.02em; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {COLORS["border"]}; }}
[data-testid="stExpander"] details {{ border-color: {COLORS["border"]}; border-radius: 10px; }}
code {{ font-family: 'JetBrains Mono', ui-monospace, monospace; }}
/* Streamlit only shows the sidebar's collapse button on hover; keep it visible. */
[data-testid="stSidebarCollapseButton"] {{
    display: flex !important; visibility: visible !important;
}}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] {{
    border: 1px solid {COLORS["border"]}; border-radius: 8px; background: {COLORS["surface"]};
}}
/* Chosen dataset: set apart from the dropdown, with a small source line below. */
.st-key-dataset-info {{ margin-top: 0.75rem; gap: 0.35rem; }}
.st-key-dataset-info .source {{ font-size: 0.72rem; color: {COLORS["muted"]}; margin-top: 0.6rem; }}
.st-key-dataset-info .source a {{ color: {COLORS["muted"]}; }}
/* Credit line pinned to the bottom of the sidebar. */
[data-testid="stSidebarUserContent"] {{ padding-bottom: 4.5rem; }}
.st-key-sidebar-footer {{
    position: absolute; bottom: 0; left: 0; right: 0;
    padding: 12px 1.5rem 14px; border-top: 1px solid {COLORS["border"]};
    background: {COLORS["bg"]};
}}
[data-testid="stSidebarContent"] {{ position: relative; }}
.brand {{ font-size: 1.15rem; font-weight: 700; letter-spacing: -0.02em; color: {COLORS["text"]}; }}
.subbrand {{
    color: {COLORS["accent"]}; font-size: 0.68rem; font-weight: 600;
    letter-spacing: 0.08em; text-transform: uppercase; margin-top: 2px;
}}
.tagline {{ color: {COLORS["muted"]}; font-size: 0.85rem; margin: 2px 0 14px; }}
.eyebrow {{
    color: {COLORS["accent"]}; font-size: 0.72rem; font-weight: 600;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: -6px;
}}
.lede {{ color: {COLORS["muted"]}; max-width: 760px; margin-top: -4px; }}
.kind {{
    display: inline-block; font-size: 0.7rem; font-weight: 600; letter-spacing: 0.04em;
    text-transform: uppercase; color: {COLORS["accent"]};
    background: rgba(59, 130, 246, 0.12); border-radius: 6px; padding: 2px 8px; margin-right: 10px;
}}
.reason {{ color: {COLORS["muted"]}; font-size: 0.85rem; }}
</style>
"""


def plotly_template() -> go.layout.Template:
    axis = {
        "gridcolor": COLORS["grid"],
        "zerolinecolor": COLORS["grid"],
        "linecolor": COLORS["border"],
        "tickfont": {"color": COLORS["muted"]},
    }
    return go.layout.Template(
        layout={
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"family": FONT, "size": 12, "color": COLORS["muted"]},
            "colorway": SERIES,
            "colorscale": {"sequential": SCALE},
            "margin": {"l": 48, "r": 16, "t": 16, "b": 40},
            "hoverlabel": {
                "bgcolor": COLORS["surface"],
                "bordercolor": COLORS["border"],
                "font": {"family": FONT, "color": COLORS["text"], "size": 12},
            },
            "xaxis": axis,
            "yaxis": axis,
        }
    )


def register() -> None:
    """Make the dark theme the default for every Plotly figure."""
    pio.templates["dv_dark"] = plotly_template()
    pio.templates.default = "dv_dark"
