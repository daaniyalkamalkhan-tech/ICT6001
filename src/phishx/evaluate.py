"""Evaluate the trained models and the explanations.

Run after training:  python -m phishx.evaluate

Writes results/metrics.json plus CSV tables used for the report charts.
Every held-out set is scored once.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from .readability import fk_grade
from sklearn.metrics import (brier_score_loss, f1_score, precision_score, recall_score,
                             roc_auc_score)

from .data import PROCESSED, ROOT, SEED, tld_group
from .explain import Checker, NO_WARNING, PHISHING, UNSURE, reason_text
from .features import PLAIN_NAMES, parse_url

MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
MODEL_FILES = {
    "decision_tree_host": "decision_tree_host.joblib",
    "random_forest_host": "random_forest_host.joblib",
    "xgboost_host": "phishx_xgb.joblib",
    "xgboost_full": "xgboost_full.joblib",
}


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    neg = y == 0
    out = {
        "n": int(len(y)),
        "phishing": int(y.sum()),
        "recall": float(recall_score(y, yhat, zero_division=0)) if y.sum() else None,
        "precision": float(precision_score(y, yhat, zero_division=0)) if yhat.sum() else None,
        "f1": float(f1_score(y, yhat, zero_division=0)) if y.sum() else None,
        "fpr": float(yhat[neg].mean()) if neg.any() else None,
        "brier": float(brier_score_loss(y, p)),
    }
    if 0 < y.sum() < len(y):
        out["auc"] = float(roc_auc_score(y, p))
    return out


def bands(p, low=0.30, high=0.70):
    return {"no_warning": float((p < low).mean()), "unsure": float(((p >= low) & (p < high)).mean()),
            "likely_phishing": float((p >= high).mean())}


def r(x, nd=4):
    if isinstance(x, dict):
        return {k: r(v, nd) for k, v in x.items()}
    if isinstance(x, float):
        return round(x, nd)
    return x


def main():
    t0 = time.time()
    phi = pd.read_csv(os.path.join(PROCESSED, "phiusiil_split.csv.gz"))
    test = phi[phi.split == "test"].reset_index(drop=True)
    ext = pd.read_csv(os.path.join(PROCESSED, "external.csv"))
    login = pd.read_csv(os.path.join(PROCESSED, "login.csv"))
    short = pd.read_csv(os.path.join(PROCESSED, "shortened.csv"))
    out = {"detection": {}, "login_pages": {}, "fairness": {}}
    scores = {}

    # ------------------------------------------------------------ detection
    for tag, fname in MODEL_FILES.items():
        b = joblib.load(os.path.join(MODELS, fname))
        sc = lambda urls: b["calibrated"].predict_proba(b["builder"].transform(urls))[:, 1]
        p_test, p_ext, p_login = sc(test.url), sc(ext.url), sc(login.url)
        scores[tag] = {"test": p_test, "external": p_ext, "login": p_login}
        out["detection"][tag] = {"in_dataset": metrics(test.y.values, p_test),
                                 "external": metrics(ext.y.values, p_ext)}
        out["login_pages"][tag] = {"fpr": float((p_login >= 0.5).mean()),
                                   "false_alarms": int((p_login >= 0.5).sum()), "n": int(len(login))}
        print(tag, json.dumps(r(out["detection"][tag], 3)), f"login FPR={out['login_pages'][tag]['fpr']:.3f}",
              flush=True)

    # chart table: F1 by model and test set
    rows = []
    for tag in ("decision_tree_host", "random_forest_host", "xgboost_host", "xgboost_full"):
        for s in ("in_dataset", "external"):
            rows.append({"model": tag, "test_set": s, "f1": out["detection"][tag][s]["f1"],
                         "recall": out["detection"][tag][s]["recall"], "fpr": out["detection"][tag][s]["fpr"]})
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "f1_by_model.csv"), index=False)

    # ------------------------------------------------------------ app model details
    chk = Checker(os.path.join(MODELS, MODEL_FILES["xgboost_host"]))
    p_ext = scores["xgboost_host"]["external"]
    out["verdict_bands_external"] = bands(p_ext)
    yext = ext.y.values
    out["verdict_bands_login"] = bands(scores["xgboost_host"]["login"])
    legit_ext = ext[ext.y == 0].assign(p=p_ext[yext == 0])
    out["external_fpr_by_tranco_band"] = {k: float((g.p >= 0.5).mean()) for k, g in legit_ext.groupby("band")}
    out["external_false_alarm_examples"] = legit_ext.sort_values("p", ascending=False).url.head(15).tolist()
    # full-URL model on the same Tranco sites written with "www." (shortcut check)
    bf = joblib.load(os.path.join(MODELS, MODEL_FILES["xgboost_full"]))
    www_urls = "https://www." + legit_ext.url.str.replace("https://", "", regex=False)
    p_www = bf["calibrated"].predict_proba(bf["builder"].transform(www_urls))[:, 1]
    out["full_model_tranco_fpr"] = {"without_www": out["detection"]["xgboost_full"]["external"]["fpr"],
                                    "with_www": float((p_www >= 0.5).mean())}
    yext = ext.y.values
    missed = (yext == 1) & (p_ext < 0.5)
    out["external_missed_phishing"] = {"n": int(missed.sum()),
                                       "in_unsure_band": int((missed & (p_ext >= 0.30)).sum())}

    # shortened links: rule-based Unsure
    short_labels = [chk.check(u).label for u in short.url]
    out["shortened_links"] = {"n": int(len(short)), "unsure": int(sum(l == UNSURE for l in short_labels)),
                              "domains": dict(Counter(short.group).most_common(10))}

    # HTTPS share among phishing: PhiUSIIL vs OpenPhish (explains the external drop)
    https = lambda s: float(s.str.lower().str.startswith("https").mean())
    out["https_share"] = {"phiusiil_phishing": https(phi[phi.y == 1].url),
                          "phiusiil_legitimate": https(phi[phi.y == 0].url),
                          "openphish_external": https(ext[ext.y == 1].url)}
    out["path_share"] = {
        "phiusiil_legitimate": float(phi[phi.y == 0].url.map(lambda u: parse_url(u).path not in ("", "/")).mean()),
        "phiusiil_phishing": float(phi[phi.y == 1].url.map(lambda u: parse_url(u).path not in ("", "/")).mean())}
    out["hosting_platform_share"] = {
        "openphish_external": float(ext[ext.y == 1].url.map(lambda u: parse_url(u).is_private).mean()),
        "phiusiil_phishing": float(phi[phi.y == 1].url.map(lambda u: parse_url(u).is_private).mean())}

    # fairness: FPR by ending on legitimate in-dataset test URLs
    legit = test[test.y == 0].copy()
    legit["p"] = scores["xgboost_host"]["test"][test.y.values == 0]
    legit["tld_group"] = legit.url.map(tld_group)
    fpr_by = (legit.p >= 0.5).groupby(legit.tld_group).mean()
    out["fairness"] = {"fpr_by_tld_group": fpr_by.to_dict(),
                       "n_by_tld_group": legit.tld_group.value_counts().to_dict(),
                       "max_gap_points": float((fpr_by.max() - fpr_by.min()) * 100)}

    # login-page false alarms: which features drove them
    lp = login.assign(p=scores["xgboost_host"]["login"])
    fa = lp[lp.p >= 0.5]
    top_reason = Counter()
    for u in fa.url:
        c = chk.check(u).contributions
        top_reason[max(c, key=c.get)] += 1
    out["login_pages"]["false_alarm_urls"] = fa.url.tolist()
    out["login_pages"]["false_alarm_top_feature"] = dict(top_reason)

    # ------------------------------------------------------------ SHAP global importance
    rng = np.random.RandomState(SEED)
    sample = test.sample(n=min(5000, len(test)), random_state=SEED)
    sv = chk.shap_values(sample.url)
    imp = pd.DataFrame({"feature": chk.builder.features, "mean_abs_shap": np.abs(sv).mean(0)})
    imp["plain_name"] = imp.feature.map(PLAIN_NAMES)
    imp.sort_values("mean_abs_shap", ascending=False).to_csv(os.path.join(RESULTS, "shap_importance_host.csv"),
                                                             index=False)
    full = Checker(os.path.join(MODELS, MODEL_FILES["xgboost_full"]))
    svf = full.shap_values(sample.url)
    impf = pd.DataFrame({"feature": full.builder.features, "mean_abs_shap": np.abs(svf).mean(0)})
    impf["plain_name"] = impf.feature.map(PLAIN_NAMES)
    impf["shortcut_feature"] = impf.feature.isin(["uses_https", "has_www", "url_length", "path_length",
                                                   "num_path_segments", "query_length", "num_special_chars"])
    impf = impf.sort_values("mean_abs_shap", ascending=False)
    impf.to_csv(os.path.join(RESULTS, "shap_importance_full.csv"), index=False)
    out["full_model_shortcut_share_of_shap"] = float(impf[impf.shortcut_feature].mean_abs_shap.sum()
                                                     / impf.mean_abs_shap.sum())

    # ------------------------------------------------------------ explanation checks (no users)
    X = chk.builder.transform(sample.url)
    base = chk.booster.predict(X, output_margin=True)
    medians = chk.builder.transform(phi[phi.split == "train"].sample(20000, random_state=SEED).url).median()
    wins, n_f = 0, 0
    nfeat = X.shape[1]
    for i in range(len(X)):
        order = np.argsort(-np.abs(sv[i]))
        top3 = order[:3]
        rand3 = rng.choice(order[3:], 3, replace=False)
        xt, xr = X.iloc[[i]].copy(), X.iloc[[i]].copy()
        xt.iloc[0, top3] = medians.iloc[top3].values
        xr.iloc[0, rand3] = medians.iloc[rand3].values
        d_top = abs(base[i] - chk.booster.predict(xt, output_margin=True)[0])
        d_rand = abs(base[i] - chk.booster.predict(xr, output_margin=True)[0])
        if d_top == 0 and d_rand == 0:
            continue
        n_f += 1
        wins += d_top > d_rand
    out["explanation_fidelity"] = {"n": n_f, "share_top3_beats_random3": wins / n_f}

    # stability (a): trivially different URLs -> identical reasons
    # stability (b): one character changed in the website name -> same top reason
    def trivial_variants(u):
        p = parse_url(u)
        rest = p.path + (("?" + p.query) if p.query else "")
        return [f"https://www.{p.host}{rest}", f"http://{p.host.upper()}{rest}/", f"{p.host}{rest}?utm_source=email"]

    def one_char_variant(u, rs):
        p = parse_url(u)
        h = p.host
        name_end = len(h) - len(p.suffix) - 1 if p.suffix else len(h)
        letters = [i for i, ch in enumerate(h[:name_end]) if ch.isalnum()]
        if not letters:
            return None
        i = rs.choice(letters)
        ch = h[i]
        new = str((int(ch) + 1) % 10) if ch.isdigit() else ("a" if ch != "a" else "e")
        return f"{p.scheme}://{h[:i]}{new}{h[i + 1:]}{p.path}"

    stab_sample = sample.head(1000)
    same_trivial, same_top, n_b = 0, 0, 0
    rs = np.random.RandomState(SEED)
    n_a = 0
    for u in stab_sample.url:
        v0 = chk.check(u)
        try:
            variants = [chk.check(t).reasons for t in trivial_variants(u)]
            n_a += 1
            same_trivial += all(rs_ == v0.reasons for rs_ in variants)
        except ValueError:
            pass
        alt = one_char_variant(u, rs)
        if alt:
            try:
                same_top += chk.check(alt).reasons[:1] == v0.reasons[:1]
                n_b += 1
            except ValueError:
                pass
    out["explanation_stability"] = {"trivial_variants_identical": same_trivial / max(n_a, 1),
                                    "one_char_change_same_top_reason": same_top / max(n_b, 1),
                                    "n": int(len(stab_sample))}

    # readability of every reason the tool can show
    sentences, tips = set(), set()
    for u in pd.concat([sample.url.head(2000), ext.url, login.url]):
        v = chk.check(u)
        sentences.update(v.reasons)
        tips.add(v.tip)
    sentences = sorted(sentences)
    grades = [fk_grade(s) for s in sentences]
    words = [len(s.split()) for s in sentences]
    out["readability"] = {"unique_reasons": len(sentences), "mean_fk_grade": float(np.mean(grades)),
                          "max_fk_grade": float(np.max(grades)),
                          "tips_fk_grade": {t: round(fk_grade(t), 2) for t in sorted(tips)},
                          "share_at_or_below_year7": float(np.mean(np.array(grades) <= 7)),
                          "max_words_per_reason": int(max(words)), "share_15_words_or_fewer": float(np.mean(np.array(words) <= 15))}

    # speed: one full check (validate, features, model, SHAP, reasons) on a laptop-class CPU
    urls = list(pd.concat([ext.url.sample(100, random_state=SEED), test.url.sample(100, random_state=SEED)]))
    t = time.perf_counter()
    secs = [chk.check(u).seconds for u in urls]
    out["speed"] = {"n": len(urls), "mean_seconds": float(np.mean(secs)), "max_seconds": float(np.max(secs)),
                    "p95_seconds": float(np.percentile(secs, 95))}

    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS, "metrics.json"), "w") as fh:
        json.dump(r(out), fh, indent=2)
    print(json.dumps(r(out, 4), indent=2)[:6000])


if __name__ == "__main__":
    main()
