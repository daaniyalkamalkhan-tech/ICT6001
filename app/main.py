"""Link Checker: Streamlit prototype for small business staff.

Run from the repo root:  streamlit run app/main.py

The app reads only the text of the link. It never opens the link and
stores nothing that is checked (NFR4).
"""

from __future__ import annotations

import io
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from phishx.explain import NO_WARNING, PHISHING, UNSURE, Checker  # noqa: E402

MAX_CSV_ROWS = 1000

st.set_page_config(page_title="Link Checker", page_icon=None, layout="centered")


@st.cache_resource
def get_checker() -> Checker:
    return Checker()


def show_verdict(v) -> None:
    pct = f"phishing score {min(max(v.score, 0.01), 0.99) * 100:.0f}%"
    if v.label == PHISHING:
        st.error(f"**{v.label}** · {pct}")
    elif v.label == UNSURE:
        st.warning(f"**{v.label}** · {pct}")
    else:
        st.success(f"**{v.label}** · {pct}")
    st.markdown("**Why we think so**")
    for i, reason in enumerate(v.reasons, 1):
        st.markdown(f"{i}. {reason}")
    st.info(f"Tip: {v.tip}")


st.title("Link Checker")
st.caption("Paste a link before you click it. The link is not opened and nothing you check is stored.")

single, batch = st.tabs(["Check one link", "Check a list (CSV)"])

with single:
    with st.form("check"):
        text = st.text_input("Link", placeholder="https://example.com/login", key="url")
        submitted = st.form_submit_button("Check link")
    if submitted:
        try:
            show_verdict(get_checker().check(text))
        except ValueError as err:
            st.error(str(err))

with batch:
    st.write(f"Upload a CSV with a column named **url** (up to {MAX_CSV_ROWS} rows).")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        df = pd.read_csv(upload)
        if "url" not in df.columns:
            st.error("The file needs a column named url.")
        else:
            rows = []
            for u in df["url"].astype(str).head(MAX_CSV_ROWS):
                try:
                    v = get_checker().check(u)
                    rows.append({"url": u, "verdict": v.label, "score": round(v.score, 3),
                                 "reason_1": (v.reasons + [""])[0]})
                except ValueError as err:
                    rows.append({"url": u, "verdict": "Invalid link", "score": None, "reason_1": str(err)})
            out = pd.DataFrame(rows)
            st.dataframe(out, use_container_width=True)
            buf = io.StringIO()
            out.to_csv(buf, index=False)
            st.download_button("Download results", buf.getvalue(), "link_check_results.csv", "text/csv")
