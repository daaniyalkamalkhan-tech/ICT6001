"""Profile PhiUSIIL URL shapes by class (dataset profiling, Week 5).

Run:  python scripts/profile_data.py
Writes results/profile.json. The key finding: every legitimate URL in
PhiUSIIL is an https://www. homepage with no path, so scheme, "www." and
path features would let a model separate the classes by URL shape alone.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from phishx.data import ROOT, load_phiusiil  # noqa: E402
from phishx.features import parse_url  # noqa: E402


def main():
    df = load_phiusiil()
    p = df.url.map(parse_url)
    df = df.assign(
        https=p.map(lambda x: x.scheme == "https"),
        www=p.map(lambda x: x.had_www),
        has_path=p.map(lambda x: x.path not in ("", "/")),
        has_query=p.map(lambda x: bool(x.query)),
        hosting_platform=p.map(lambda x: x.is_private),
        url_length=df.url.str.len(),
    )
    out = {"rows": int(len(df)), "phishing": int(df.y.sum()), "legitimate": int((df.y == 0).sum()),
           "by_class": {}}
    for y, name in ((1, "phishing"), (0, "legitimate")):
        g = df[df.y == y]
        out["by_class"][name] = {
            "share_https": round(float(g.https.mean()), 4),
            "share_www": round(float(g.www.mean()), 4),
            "share_with_path": round(float(g.has_path.mean()), 4),
            "share_with_query": round(float(g.has_query.mean()), 4),
            "share_on_hosting_platform": round(float(g.hosting_platform.mean()), 4),
            "median_url_length": float(g.url_length.median()),
        }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "profile.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
