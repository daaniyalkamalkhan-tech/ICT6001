"""Verdicts and plain-English reasons (FR2, FR3, FR4, FR6).

The calibrated model gives a phishing probability. SHAP TreeExplainer on the
underlying XGBoost model gives each feature's push towards or away from
"phishing" for this one URL; the three strongest pushes in the direction of
the verdict become the reasons shown to staff.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import shap

from .features import FeatureBuilder, is_shortener, parse_url
from .validate import validate_url

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_MODEL = os.path.join(ROOT, "models", "phishx_xgb.joblib")

LOW, HIGH = 0.30, 0.70  # "Unsure" band on the calibrated score (FR6)

PHISHING = "Likely phishing"
UNSURE = "Unsure"
NO_WARNING = "No warning signs found"

TIP_PHISHING = ("Do not enter your password or pay anything. Type the real site's address "
                "yourself, or ask your IT provider.")
TIP_UNSURE = "Check with the sender another way, such as a phone call, before you open it."
TIP_NO_WARNING = "No tool is perfect. If the message feels urgent or odd, check with the sender."
SHORTENER_REASONS = [
    "The real address is hidden behind a link shortener.",
    "Finding the real address means opening the link, which this tool never does.",
    "Scammers often use short links to hide fake websites.",
]


def _tld(p) -> str:
    return "." + p.icann_suffix if p.icann_suffix else "this ending"


# feature -> (reason when it pushes towards phishing, reason when it pushes away)
def reason_text(feature: str, value: float, url: str, towards_phishing: bool) -> str:
    p = parse_url(url)
    v = int(round(value)) if feature not in ("digit_ratio", "tld_risk", "host_entropy") else value
    warn = {
        "host_length": "The length of the website name is typical of scam sites.",
        "num_subdomains": ("The address has an extra part before the main name." if v == 1
                           else f"The address has {v} extra parts before the main name."),
        "subdomain_length": "The part before the main name looks like scam sites.",
        "domain_length": "The main name has an unusual length for a real site.",
        "num_dots": "The address has many dots, which can hide the real site.",
        "num_hyphens": f"The website name has {v} hyphens, common in fake sites.",
        "num_digits": "The website name contains many numbers.",
        "digit_ratio": "Numbers make up a large share of the website name.",
        "is_ip": "The link uses a number address instead of a website name.",
        "has_port": "The link points to an unusual port number.",
        "is_punycode": "The name uses special letters that can copy a real name.",
        "tld_length": f"The ending {_tld(p)} is unusual.",
        "tld_risk": f"The ending {_tld(p)} is common among scam sites.",
        "on_hosting_platform": "The site is on a free website builder that scammers often use.",
        "brand_misuse": "It uses a brand name in an address that brand does not own.",
        "security_words": "The name uses words like 'login' or 'verify' to look official.",
        "host_entropy": "The website name looks like random letters.",
        "max_consonant_run": "The website name has long runs of random-looking letters.",
        "longest_label": "The longest part of the website name looks like scam sites.",
        "uses_https": "The link does not use a secure (https) connection.",
        "has_www": "The address does not start with www.",
        "url_length": "The full link is unusually long.",
        "path_length": "The part after the website name is long.",
        "num_path_segments": "The link has many folders after the website name.",
        "query_length": "The link carries a long string of extra data.",
        "num_special_chars": "The link has many symbols.",
    }
    calm = {
        "host_length": "The website name is a typical length.",
        "num_subdomains": "The address has a simple structure.",
        "subdomain_length": "The part before the main name looks normal.",
        "domain_length": "The main name has a typical length.",
        "num_dots": "The address has few dots.",
        "num_hyphens": "The website name has few or no hyphens.",
        "num_digits": "The website name has few or no numbers.",
        "digit_ratio": "The website name is mostly letters.",
        "is_ip": "The link uses a website name, not a number address.",
        "has_port": "The link uses a standard port.",
        "is_punycode": "The name uses plain letters.",
        "tld_length": f"The ending {_tld(p)} is common.",
        "tld_risk": f"The ending {_tld(p)} is rarely used by scam sites.",
        "on_hosting_platform": "The site is not on a free website builder.",
        "brand_misuse": "It does not misuse a well-known brand name.",
        "security_words": "The name has no words like 'login' or 'verify'.",
        "host_entropy": "The website name looks like real words.",
        "max_consonant_run": "The website name is easy to pronounce.",
        "longest_label": "No part of the website name looks unusual.",
        "uses_https": "The link uses a secure (https) connection.",
        "has_www": "The address starts with www.",
        "url_length": "The full link is a normal length.",
        "path_length": "There is little after the website name.",
        "num_path_segments": "The link has few folders.",
        "query_length": "The link carries little extra data.",
        "num_special_chars": "The link has few symbols.",
    }
    return (warn if towards_phishing else calm)[feature]


@dataclass
class Verdict:
    url: str
    label: str
    score: float | None
    reasons: list[str] = field(default_factory=list)
    tip: str = ""
    seconds: float = 0.0
    contributions: dict | None = None


class Checker:
    """Loads the saved model bundle once and checks URLs."""

    def __init__(self, model_path: str = DEFAULT_MODEL):
        bundle = joblib.load(model_path)
        self.builder: FeatureBuilder = bundle["builder"]
        self.calibrated = bundle["calibrated"]
        self.booster = bundle["raw"]
        self.low, self.high = bundle.get("band", (LOW, HIGH))
        self.explainer = shap.TreeExplainer(self.booster)

    def score(self, urls) -> np.ndarray:
        X = self.builder.transform(urls)
        return self.calibrated.predict_proba(X)[:, 1]

    def shap_values(self, urls) -> np.ndarray:
        X = self.builder.transform(urls)
        return np.asarray(self.explainer.shap_values(X))

    def label_for(self, score: float) -> str:
        if score >= self.high:
            return PHISHING
        if score >= self.low:
            return UNSURE
        return NO_WARNING

    def check(self, text: str, n_reasons: int = 3) -> Verdict:
        t0 = time.perf_counter()
        v = validate_url(text)
        if not v.ok:
            raise ValueError(v.error)
        url = v.url
        X = self.builder.transform([url])
        score = float(self.calibrated.predict_proba(X)[0, 1])
        contrib = np.asarray(self.explainer.shap_values(X))[0]
        names = self.builder.features
        label = self.label_for(score)
        if is_shortener(url):
            label = UNSURE
        # reasons follow the direction of the verdict
        towards = label in (PHISHING, UNSURE)
        order = np.argsort(-contrib if towards else contrib)
        reasons = []
        if is_shortener(url):
            reasons.extend(SHORTENER_REASONS[:n_reasons])
        for i in order:
            if len(reasons) >= n_reasons:
                break
            c = contrib[i]
            if (towards and c <= 0) or (not towards and c >= 0):
                continue
            reasons.append(reason_text(names[i], float(X.iloc[0, i]), url, towards))
        tip = {PHISHING: TIP_PHISHING, UNSURE: TIP_UNSURE, NO_WARNING: TIP_NO_WARNING}[label]
        return Verdict(url=url, label=label, score=score, reasons=reasons, tip=tip,
                       seconds=time.perf_counter() - t0,
                       contributions=dict(zip(names, map(float, contrib))))
