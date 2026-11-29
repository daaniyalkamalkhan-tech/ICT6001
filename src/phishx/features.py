"""URL-only feature extraction.

Two feature sets are built from the URL text alone (NFR4: the link is never
opened):

* HOST_FEATURES  - the model used by the tool. Built from the website name
  only, after removing "www." and the scheme.
* FULL_FEATURES  - HOST_FEATURES plus scheme, "www." and path/query
  features. Used only to measure the PhiUSIIL shortcut: every legitimate
  URL in PhiUSIIL is a bare https://www. homepage, so these extra features
  separate the classes in the dataset without telling us much about real
  phishing.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tldextract

from .shorteners import SHORTENER_DOMAINS

# Offline Public Suffix List snapshot bundled with tldextract; private
# suffixes (e.g. vercel.app, blogspot.com) count as public suffixes, so
# "scam.vercel.app" is its own registered domain.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)
_EXTRACT_ICANN = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=False)

BRANDS_LONG = (
    "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "onedrive",
    "sharepoint", "netflix", "amazon", "facebook", "instagram", "whatsapp",
    "google", "gmail", "mygov", "auspost", "commbank", "netbank", "westpac",
    "stgeorge", "metamask", "coinbase", "binance", "linkedin", "docusign",
    "dropbox", "adobe", "telstra", "optus", "medicare", "centrelink", "fedex",
    "steam", "roblox", "spotify", "ebay", "yahoo", "hotmail", "chase", "wellsfargo",
    "citibank", "hsbc", "santander", "netflix", "trustwallet", "ledger", "opensea",
)
# Registered names that the brands themselves own, so a brand word there
# is not misuse (e.g. login.microsoftonline.com).
BRAND_OWNED = frozenset({
    "microsoftonline.com", "microsoft365.com", "office.com", "outlook.com",
    "googleusercontent.com", "googleapis.com", "amazonaws.com", "amazon.com.au",
    "paypalobjects.com", "paypal.me", "icloud.com", "apple.com", "netflix.net",
    "facebook.net", "fbcdn.net", "whatsapp.net", "linkedin.com", "adobe.io",
    "adobelogin.com", "docusign.net", "dropboxusercontent.com", "steamcommunity.com",
    "steampowered.com", "commbank.com.au", "netbank.com.au", "westpac.com.au",
    "auspost.com.au", "my.gov.au", "ato.gov.au", "anz.com", "anz.com.au", "nab.com.au",
    "telstra.com.au", "optus.com.au", "servicesaustralia.gov.au", "ebay.com.au",
    "yahoo.co.jp", "chase.com", "wellsfargo.com", "hsbc.com.au", "dhl.com", "ups.com",
    "usps.com", "irs.gov", "fedex.com", "google.com.au", "spotify.com", "roblox.com",
})
BRANDS_SHORT = ("ato", "nab", "anz", "dhl", "usps", "ups", "irs", "aol", "bt")
SECURITY_WORDS = (
    "login", "signin", "logon", "verify", "verification", "secure", "security",
    "account", "update", "confirm", "support", "recover", "unlock", "auth",
    "wallet", "billing", "payment", "webmail", "helpdesk", "validate", "suspend",
)
_VOWELS = set("aeiou")


@dataclass(frozen=True)
class ParsedURL:
    scheme: str
    host: str            # lower case, idna, no "www.", no port
    port: int | None
    path: str
    query: str
    subdomain: str
    domain: str          # registered label, e.g. "paypal" in paypal.com
    suffix: str          # public suffix (private suffixes included)
    registered: str      # domain + suffix, e.g. "scam.vercel.app"
    icann_suffix: str    # ICANN-only suffix, e.g. "app" for scam.vercel.app
    is_private: bool     # suffix comes from the PSL private section
    is_ip: bool
    had_www: bool


def _strip_www(host: str) -> tuple[str, bool]:
    if host.startswith("www.") and host.count(".") >= 2:
        return host[4:], True
    return host, False


@lru_cache(maxsize=200_000)
def parse_url(url: str) -> ParsedURL:
    s = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", s):
        s = "http://" + s
    parts = urlsplit(s)
    host = (parts.hostname or "").rstrip(".").lower()
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        pass
    try:
        port = parts.port
    except ValueError:
        port = None
    scheme = parts.scheme.lower()
    if (scheme, port) in {("http", 80), ("https", 443)}:
        port = None
    host, had_www = _strip_www(host)
    ext = _EXTRACT(host)
    icann = _EXTRACT_ICANN(host)
    is_ip = bool(re.fullmatch(r"[\d.]+", host)) or host.startswith("[") or ":" in host
    registered = host if is_ip else (ext.top_domain_under_public_suffix or host)
    return ParsedURL(
        scheme=scheme,
        host=host,
        port=port,
        path=parts.path or "",
        query=parts.query or "",
        subdomain=ext.subdomain,
        domain=ext.domain,
        suffix=ext.suffix,
        registered=registered,
        icann_suffix=icann.suffix,
        is_private=bool(ext.is_private) and not is_ip,
        is_ip=is_ip,
        had_www=had_www,
    )


def normalise_url(url: str) -> str:
    """Key used for de-duplication: lower-case host, no default port,
    no "www.", no trailing slash (Week 7, Section 4.3)."""
    p = parse_url(url)
    netloc = p.host + (f":{p.port}" if p.port else "")
    path = p.path.rstrip("/")
    query = f"?{p.query}" if p.query else ""
    return f"{p.scheme}://{netloc}{path}{query}"


def registered_domain(url: str) -> str:
    return parse_url(url).registered


def is_shortener(url: str) -> bool:
    p = parse_url(url)
    return p.host in SHORTENER_DOMAINS or p.registered in SHORTENER_DOMAINS


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def _max_consonant_run(s: str) -> int:
    best = run = 0
    for ch in s:
        if ch.isalpha() and ch not in _VOWELS:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def _tokens(host: str) -> list[str]:
    return [t for t in re.split(r"[.\-_]", host) if t]


def _brand_misuse(p: ParsedURL) -> int:
    """1 if a well-known brand name appears in the website name but the
    registered name is not that brand (e.g. paypal-login.com)."""
    if p.is_ip or p.registered in BRAND_OWNED:
        return 0
    owner = p.domain
    toks = _tokens(p.host)
    for b in BRANDS_LONG:
        if b in p.host and owner != b:
            return 1
    for b in BRANDS_SHORT:
        if b in toks and owner != b:
            return 1
    return 0


def _security_words(p: ParsedURL) -> int:
    name = p.host[: -len(p.suffix) - 1] if p.suffix and p.host.endswith(p.suffix) else p.host
    return int(sum(1 for w in SECURITY_WORDS if w in name))


HOST_FEATURES = [
    "host_length",
    "num_subdomains",
    "subdomain_length",
    "domain_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "digit_ratio",
    "is_ip",
    "has_port",
    "is_punycode",
    "tld_length",
    "tld_risk",
    "on_hosting_platform",
    "brand_misuse",
    "security_words",
    "host_entropy",
    "max_consonant_run",
    "longest_label",
]

SHORTCUT_FEATURES = [
    "uses_https",
    "has_www",
    "url_length",
    "path_length",
    "num_path_segments",
    "query_length",
    "num_special_chars",
]

FULL_FEATURES = HOST_FEATURES + SHORTCUT_FEATURES

PLAIN_NAMES = {
    "host_length": "Website name length",
    "num_subdomains": "Number of subdomains",
    "subdomain_length": "Subdomain length",
    "domain_length": "Main name length",
    "num_dots": "Dots in website name",
    "num_hyphens": "Hyphens in website name",
    "num_digits": "Digits in website name",
    "digit_ratio": "Share of digits",
    "is_ip": "Number address (IP)",
    "has_port": "Unusual port",
    "is_punycode": "Look-alike characters",
    "tld_length": "Ending length",
    "tld_risk": "Risky ending (TLD)",
    "on_hosting_platform": "Free site-builder host",
    "brand_misuse": "Brand name misused",
    "security_words": "Login or verify words",
    "host_entropy": "Random-looking name",
    "max_consonant_run": "Long consonant runs",
    "longest_label": "Longest name part",
    "uses_https": "Uses HTTPS",
    "has_www": "Starts with www.",
    "url_length": "URL length",
    "path_length": "Path length",
    "num_path_segments": "Path segments",
    "query_length": "Query length",
    "num_special_chars": "Special characters",
}


def raw_features(url: str) -> dict:
    """Features that need no fitting. tld_risk is added by FeatureBuilder."""
    p = parse_url(url)
    name = p.host
    labels = name.split(".")
    digits = sum(ch.isdigit() for ch in name)
    sub_parts = [s for s in p.subdomain.split(".") if s] if p.subdomain else []
    core = ".".join(x for x in (p.subdomain, p.domain) if x)
    path = p.path if p.path not in ("", "/") else ""
    return {
        "host_length": len(name),
        "num_subdomains": 0 if p.is_ip else len(sub_parts),
        "subdomain_length": 0 if p.is_ip else len(p.subdomain),
        "domain_length": 0 if p.is_ip else len(p.domain),
        "num_dots": name.count("."),
        "num_hyphens": name.count("-"),
        "num_digits": digits,
        "digit_ratio": digits / max(len(name), 1),
        "is_ip": int(p.is_ip),
        "has_port": int(p.port is not None),
        "is_punycode": int("xn--" in name),
        "tld_length": len(p.icann_suffix),
        "on_hosting_platform": int(p.is_private),
        "brand_misuse": _brand_misuse(p),
        "security_words": _security_words(p),
        "host_entropy": _entropy(core.replace(".", "")),
        "max_consonant_run": _max_consonant_run(core),
        "longest_label": max((len(x) for x in labels), default=0),
        "uses_https": int(p.scheme == "https"),
        "has_www": int(p.had_www),
        "url_length": len(url.strip()),
        "path_length": len(path),
        "num_path_segments": len([s for s in path.split("/") if s]),
        "query_length": len(p.query),
        "num_special_chars": sum(not ch.isalnum() for ch in url.strip()),
    }


class FeatureBuilder:
    """Turns URLs into a feature table.

    tld_risk is a smoothed phishing rate per ICANN ending (e.g. ".top"),
    learned from the training split only, so no test labels leak in.
    """

    def __init__(self, features: list[str] | None = None, smoothing: float = 20.0):
        self.features = list(features or HOST_FEATURES)
        self.smoothing = smoothing
        self.tld_rate_: dict[str, float] = {}
        self.prior_: float = 0.5

    def fit(self, urls, y):
        tlds = [parse_url(u).icann_suffix for u in urls]
        df = pd.DataFrame({"tld": tlds, "y": np.asarray(y)})
        self.prior_ = float(df.y.mean())
        g = df.groupby("tld").y.agg(["sum", "count"])
        rate = (g["sum"] + self.smoothing * self.prior_) / (g["count"] + self.smoothing)
        self.tld_rate_ = rate.to_dict()
        return self

    def tld_risk(self, url: str) -> float:
        return float(self.tld_rate_.get(parse_url(url).icann_suffix, self.prior_))

    def row(self, url: str) -> dict:
        r = raw_features(url)
        r["tld_risk"] = self.tld_risk(url)
        return {k: r[k] for k in self.features}

    def transform(self, urls) -> pd.DataFrame:
        return pd.DataFrame([self.row(u) for u in urls], columns=self.features).astype(float)
