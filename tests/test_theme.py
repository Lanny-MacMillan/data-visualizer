import plotly.graph_objects as go
import plotly.io as pio

from data_visualizer import theme


def test_register_sets_the_default_plotly_template():
    theme.register()
    assert pio.templates.default == "dv_dark"
    assert go.Figure().layout.template.layout.paper_bgcolor == "rgba(0,0,0,0)"
