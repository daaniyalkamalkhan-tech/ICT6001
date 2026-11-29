"""Data loading, cleaning, leakage control and splitting (Week 7, Section 4.3)."""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .features import is_shortener, normalise_url, parse_url, registered_domain

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
EXTERNAL = os.path.join(ROOT, "data", "external")
PROCESSED = os.path.join(ROOT, "data", "processed")
SEED = 42


def load_phiusiil(path: str | None = None) -> pd.DataFrame:
    """PhiUSIIL labels legitimate as 1; this project uses phishing = 1."""
    path = path or os.path.join(RAW, "PhiUSIIL_Phishing_URL_Dataset.csv")
    df = pd.read_csv(path, usecols=["URL", "label"])
    return pd.DataFrame({"url": df.URL.astype(str).str.strip(), "y": (df.label == 0).astype(int)})


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Exact then normalised de-duplication; adds the registered-domain group."""
    stats = {"rows_in": int(len(df))}
    df = df.drop_duplicates("url")
    stats["after_exact_dedup"] = int(len(df))
    df = df.assign(key=df.url.map(normalise_url))
    # a URL that appears with both labels is ambiguous: drop all copies
    conflict = df.groupby("key").y.nunique()
    conflict_keys = set(conflict[conflict > 1].index)
    stats["label_conflicts_removed"] = int(df.key.isin(conflict_keys).sum())
    df = df[~df.key.isin(conflict_keys)].drop_duplicates("key")
    stats["after_normalised_dedup"] = int(len(df))
    df = df.assign(group=df.url.map(registered_domain)).reset_index(drop=True)
    stats["registered_domains"] = int(df.group.nunique())
    stats["phishing"] = int(df.y.sum())
    stats["legitimate"] = int((df.y == 0).sum())
    return df, stats


def grouped_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """70/15/15 split in which each registered domain sits in one split only.

    StratifiedGroupKFold with 20 folds gives 5% blocks that keep the class
    balance; 3 blocks -> test, 3 -> validation, 14 -> training.
    """
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for i, (_, idx) in enumerate(sgkf.split(df.url, df.y, df.group)):
        fold[idx] = i
    split = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    return df.assign(split=split)


# ---------------------------------------------------------------- external sets

def load_openphish(folder: str | None = None) -> pd.DataFrame:
    """OpenPhish community feed snapshots (twice daily, 3-20 Nov 2026)."""
    folder = folder or os.path.join(RAW, "openphish_snapshots")
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "feed_*.txt"))):
        seen = re.search(r"feed_(.+)\.txt$", os.path.basename(f)).group(1)
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                u = line.strip()
                if u:
                    rows.append((u, seen))
    df = pd.DataFrame(rows, columns=["url", "first_seen"])
    return df.sort_values("first_seen").drop_duplicates("url").reset_index(drop=True)


def load_tranco(path: str | None = None) -> pd.DataFrame:
    path = path or os.path.join(RAW, "tranco_top1m.csv")
    return pd.read_csv(path, header=None, names=["rank", "domain"])


def sample_tranco(tranco: pd.DataFrame, known_domains: set, n_per_band: int = 667,
                  seed: int = SEED) -> pd.DataFrame:
    """Random sample within rank bands: top 1k, 1k-10k, 10k-100k."""
    bands = [(1, 1_000), (1_001, 10_000), (10_001, 100_000)]
    out = []
    for lo, hi in bands:
        pool = tranco[(tranco["rank"] >= lo) & (tranco["rank"] <= hi)].copy()
        pool["url"] = "https://" + pool.domain.astype(str)
        pool["group"] = pool.url.map(registered_domain)
        pool = pool[~pool.group.isin(known_domains)]
        pool = pool[~pool.url.map(is_shortener)]
        out.append(pool.sample(n=min(n_per_band, len(pool)), random_state=seed).assign(band=f"{lo}-{hi}"))
    df = pd.concat(out, ignore_index=True)
    return df.assign(y=0)[["url", "y", "group", "rank", "band"]]


def load_login_pages(path: str | None = None) -> pd.DataFrame:
    path = path or os.path.join(EXTERNAL, "login_pages.txt")
    with open(path, encoding="utf-8") as fh:
        urls = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    df = pd.DataFrame({"url": urls, "y": 0})
    df = df.assign(key=df.url.map(normalise_url)).drop_duplicates("key")
    return df.assign(group=df.url.map(registered_domain)).drop(columns="key").reset_index(drop=True)


def build_external(phi: pd.DataFrame, n_phish: int = 2000, seed: int = SEED) -> tuple[dict, dict]:
    """External test sets with cross-source leakage control.

    Any external URL whose registered domain appears anywhere in PhiUSIIL is
    removed (Mia et al., 2024), so the model is tested only on unseen sites.
    """
    known = set(phi.group)
    stats = {}
    op = load_openphish()
    stats["openphish_unique_urls"] = int(len(op))
    op = op.assign(key=op.url.map(normalise_url)).drop_duplicates("key")
    stats["openphish_after_normalised_dedup"] = int(len(op))
    op = op.assign(group=op.url.map(registered_domain), y=1)
    short = op[op.url.map(is_shortener)].copy()
    stats["openphish_shortened"] = int(len(short))
    op = op[~op.url.map(is_shortener)]
    before = len(op)
    op = op[~op.group.isin(known)]
    stats["openphish_removed_known_domain"] = int(before - len(op))
    stats["openphish_eligible"] = int(len(op))
    # keep at most a few URLs per registered domain so one campaign cannot dominate
    op = op.groupby("group").head(3)
    stats["openphish_after_domain_cap"] = int(len(op))
    phish = op.sample(n=min(n_phish, len(op)), random_state=seed)
    stats["openphish_sampled"] = int(len(phish))

    tranco = load_tranco()
    legit = sample_tranco(tranco, known, seed=seed)
    stats["tranco_sampled"] = int(len(legit))

    login = load_login_pages()
    stats["login_pages"] = int(len(login))

    ext = pd.concat([phish[["url", "y", "group", "first_seen"]], legit[["url", "y", "group", "band"]]],
                    ignore_index=True)
    sets = {"external": ext, "login": login, "shortened": short[["url", "y", "group", "first_seen"]]}
    return sets, stats


def tld_group(url: str) -> str:
    s = parse_url(url).icann_suffix
    if s == "au" or s.endswith(".au"):
        return ".au"
    if s == "com":
        return ".com"
    return "other"
