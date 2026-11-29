from phishx.features import (HOST_FEATURES, FeatureBuilder, is_shortener, normalise_url,
                             raw_features, registered_domain)


def test_normalise_removes_www_port_slash_and_case():
    assert normalise_url("HTTPS://WWW.Example.com:443/Path/") == "https://example.com/Path"


def test_registered_domain_uses_private_suffixes():
    assert registered_domain("https://scam-page.vercel.app/x") == "scam-page.vercel.app"
    assert registered_domain("https://login.example.com.au") == "example.com.au"


def test_host_features_ignore_scheme_www_and_path():
    b = FeatureBuilder(HOST_FEATURES).fit(["https://a.com", "http://b.top"], [0, 1])
    a = b.row("https://www.example.com")
    c = b.row("http://example.com/some/long/path?x=1")
    assert a == c


def test_brand_misuse():
    assert raw_features("http://paypal-secure-login.com")["brand_misuse"] == 1
    assert raw_features("https://www.paypal.com")["brand_misuse"] == 0
    assert raw_features("https://login.microsoftonline.com")["brand_misuse"] == 0


def test_hosting_platform_and_ip():
    assert raw_features("https://x.netlify.app")["on_hosting_platform"] == 1
    assert raw_features("http://10.0.0.1/login")["is_ip"] == 1


def test_shorteners():
    assert is_shortener("https://bit.ly/3abc")
    assert not is_shortener("https://www.bitbucket.org")


def test_tld_risk_learned_from_training_only():
    b = FeatureBuilder(HOST_FEATURES, smoothing=0).fit(["a.top", "b.top", "c.com", "d.com"], [1, 1, 0, 0])
    assert b.tld_risk("x.top") == 1.0
    assert b.tld_risk("x.com") == 0.0
    assert b.tld_risk("x.unseen") == 0.5  # falls back to the training prior
