import pytest

from data_visualizer.ask import ask, examples
from data_visualizer.profile import profile
from data_visualizer.render import figure
from data_visualizer.samples import DEFAULT, SAMPLES, load_sample
from data_visualizer.suggest import suggest


@pytest.mark.parametrize("key", list(SAMPLES))
def test_every_sample_loads_and_charts(key):
    df = load_sample(key)
    prof = profile(df)
    specs = suggest(df, prof)
    assert len(specs) >= 3
    for spec in specs:
        assert figure(df, spec).data
    for text in examples(df, prof):
        answer = ask(text, df, prof)
        assert answer.spec is not None, text
        assert figure(df, answer.spec).data


def test_messy_sample_reports_its_cleanup():
    assert len(load_sample("sales").attrs["notes"]) >= 5


def test_copies_are_independent():
    a = load_sample(DEFAULT)
    a.iloc[0, 0] = "changed"
    assert load_sample(DEFAULT).iloc[0, 0] != "changed"
