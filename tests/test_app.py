"""Automated UI scenario (Streamlit AppTest): a staff member checks links."""

import os
import time

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from conftest import MODEL, ROOT

APP = os.path.join(ROOT, "app", "main.py")
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="train the model first")


def run_check(at, url):
    at.text_input(key="url").input(url)
    at.button[0].click().run()
    return at


def test_single_check_shows_verdict_reasons_and_tip():
    at = AppTest.from_file(APP, default_timeout=60).run()
    run_check(at, "http://paypal-verify-account.top/login")
    texts = " ".join(m.value for m in at.markdown)
    assert "Why we think so" in texts
    assert len(at.info) == 1 and at.info[0].value.startswith("Tip:")
    assert (len(at.error) + len(at.warning) + len(at.success)) == 1


def test_invalid_link_shows_error():
    at = AppTest.from_file(APP, default_timeout=60).run()
    run_check(at, "not a link")
    assert any("space" in e.value or "valid" in e.value for e in at.error)


def test_scenario_200_links_timed():
    """Simulates a staff member checking 200 links (Week 7 test plan)."""
    ext = os.path.join(ROOT, "data", "processed", "external.csv")
    if not os.path.exists(ext):
        pytest.skip("run training first")
    urls = pd.read_csv(ext).url.sample(200, random_state=1).tolist()
    at = AppTest.from_file(APP, default_timeout=60).run()
    times = []
    for u in urls:
        t = time.perf_counter()
        run_check(at, u)
        times.append(time.perf_counter() - t)
        assert not at.exception
    # end-to-end per check, including the Streamlit rerun
    assert sum(times) / len(times) < 1.0
