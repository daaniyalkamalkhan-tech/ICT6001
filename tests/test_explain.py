import os
import socket

import pytest
from phishx.readability import fk_grade

from conftest import MODEL

pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="train the model first")


@pytest.fixture(scope="module")
def checker():
    from phishx.explain import Checker
    return Checker(MODEL)


def test_three_reasons_and_tip(checker):
    for u in ["http://paypal-verify-account.top/login", "https://www.abc.net.au"]:
        v = checker.check(u)
        assert v.label in {"Likely phishing", "Unsure", "No warning signs found"}
        assert len(v.reasons) == 3
        assert v.tip


def test_never_says_safe(checker):
    v = checker.check("https://www.abc.net.au")
    assert "safe" not in v.label.lower()


def test_shortener_is_unsure(checker):
    v = checker.check("https://bit.ly/3xYzAbc")
    assert v.label == "Unsure"
    assert "shortener" in v.reasons[0]


def test_invalid_input_raises(checker):
    with pytest.raises(ValueError):
        checker.check("not a link")


def test_reasons_are_short_and_plain(checker):
    for u in ["http://secure-login-update.xyz", "https://abc123-wallet.web.app", "https://www.csiro.au"]:
        for s in checker.check(u).reasons:
            assert len(s.split()) <= 15
            assert fk_grade(s) <= 9


def test_no_network_used(checker, monkeypatch):
    """NFR4: a check must work with networking blocked."""
    def blocked(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    v = checker.check("http://account-verify.example-login.top/session")
    assert v.score is not None


def test_speed_under_one_second(checker):
    checker.check("https://warmup.example.com")
    v = checker.check("http://micros0ft-support-desk.com/help")
    assert v.seconds < 1.0
