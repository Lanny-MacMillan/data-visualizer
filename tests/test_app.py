"""Every page renders with every sample dataset, without errors."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from data_visualizer.samples import SAMPLES

APP = str(Path(__file__).parents[1] / "app.py")
PAGES = ["explore", "build", "profile_page"]


def page_script(page: str) -> None:
    import importlib

    from data_visualizer import theme
    from data_visualizer.ui.state import sidebar

    theme.register()
    dataset = sidebar()
    importlib.import_module(f"data_visualizer.ui.{page}").render(dataset)


def test_app_starts_on_explore():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Suggested charts" in m.value for m in at.markdown)


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("sample", list(SAMPLES))
def test_page_renders(page, sample):
    at = AppTest.from_function(page_script, args=(page,), default_timeout=60)
    at.session_state["sample"] = sample
    at.run()
    assert not at.exception, at.exception
