"""Collect OpenPhish community feed snapshots for a date range.

OpenPhish publishes its free community feed in a public GitHub repository
that is updated twice a day, so every past snapshot is in its git history.
This script rebuilds data/raw/openphish_snapshots/ for the collection window
used in the project (3-20 November 2026, AEDT).

Run inside the isolated collection VM:
    python scripts/collect_openphish.py --since 2026-11-03 --until 2026-11-20

Only URL text is saved. No URL in the feed is ever opened.
"""

import argparse
import os
import subprocess
import tempfile

REPO = "https://github.com/openphish/public_feed"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "openphish_snapshots")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-11-03")
    ap.add_argument("--until", default="2026-11-20")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", REPO, tmp], check=True)
        log = subprocess.run(
            ["git", "-C", tmp, "log", f"--since={a.since}T00:00:00+11:00",
             f"--until={a.until}T23:59:59+11:00", "--format=%H %aI", "--", "feed.txt"],
            check=True, capture_output=True, text=True).stdout.split("\n")
        n = 0
        for line in filter(None, log):
            sha, when = line.split()
            feed = subprocess.run(["git", "-C", tmp, "show", f"{sha}:feed.txt"],
                                  check=True, capture_output=True, text=True).stdout
            # sanitise the ISO timestamp for Windows-safe filenames (no ':' or '+')
            safe_when = when.replace(":", "").replace("+", "_")
            with open(os.path.join(OUT, f"feed_{safe_when}.txt"), "w") as fh:
                fh.write(feed)
            n += 1
    print(f"saved {n} snapshots to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
