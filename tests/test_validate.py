import pytest

from phishx.validate import validate_url

# FR1 acceptance criterion: ten invalid strings are rejected
INVALID = [
    "",
    "   ",
    "hello world",
    "not a link",
    "ftp://files.example.com/a",
    "javascript:alert(1)",
    "http://",
    "localhost",
    "http://exa mple.com",
    "http://-bad-.com",
]

VALID = [
    "https://www.example.com",
    "example.com.au/login",
    "http://192.168.0.1/admin",
    "HTTPS://Sub.Example.CO.UK/path?q=1",
    "https://xn--pypal-4ve.com",
]


@pytest.mark.parametrize("text", INVALID)
def test_rejects_invalid(text):
    assert not validate_url(text).ok


@pytest.mark.parametrize("text", VALID)
def test_accepts_valid(text):
    assert validate_url(text).ok


def test_ten_invalid_strings():
    assert len(INVALID) == 10
    assert sum(not validate_url(t).ok for t in INVALID) == 10
