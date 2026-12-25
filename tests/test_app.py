"""Drive the real dashboard without a browser."""

import pytest
from streamlit.testing.v1 import AppTest

from experimentiq.data import ROOT, synthetic_experiment


@pytest.fixture
def app():
    test = AppTest.from_file(str(ROOT / "src" / "experimentiq" / "app.py"), default_timeout=30)
    test.run()
    assert not test.exception
    return test


def pick_upload(app, csv: bytes):
    app.radio[0].set_value("Your CSV").run()
    app.file_uploader[0].upload("test.csv", csv, "text/csv").run()
    assert not app.exception
    return app


def test_synthetic_example_loads(app):
    assert "Inconclusive" in app.info[0].value


def test_uploaded_csv_is_analyzed(app):
    csv = synthetic_experiment(2000, lift=1.0)[["variant", "converted"]].to_csv(index=False)
    pick_upload(app, csv.encode())
    assert "Ship" in app.success[0].value


@pytest.mark.parametrize("csv", [b"a,b\n1,2\n", b"", b"name\nx\ny\n", b"g,m\nA,\nB,1\nA,2\n"])
def test_bad_uploads_give_a_message(app, csv):
    pick_upload(app, csv)
    assert app.error


def test_planner_reacts(app):
    before = app.metric[0].value
    app.slider[0].set_value(0.9).run()
    assert int(app.metric[0].value.replace(",", "")) > int(before.replace(",", ""))
