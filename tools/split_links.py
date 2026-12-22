"""
Split a CSV of 99acres links into N batch CSVs that can each be fed to the scraper.

  python tools/split_links.py project_links/bengaluru_homish_project_links.csv --parts 7
  python tools/split_links.py project_links/bengaluru_homish_project_links.csv --names "Tosif,Deepak,Meenal"

Writes, next to the input (or into --out-dir):

  batches/<stem>_batch_1_of_7.csv ... _batch_7_of_7.csv   header "Links", one project link per row
                                                          (with --names: <stem>_tosif.csv, <stem>_deepak.csv, ...)
  batches/<stem>_skipped.csv                              "Links,reason": links the scraper cannot process
                                                          (resale / rent / builder / listing pages, duplicates)

Only project pages (...-npxid-r1234) go into the batches, duplicates (same project) are dropped, the input
order is kept, and the batches differ in size by at most one link.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import project_key, read_url_file  # noqa: E402


def split(links: list[str], parts: int) -> list[list[str]]:
    size, extra = divmod(len(links), parts)
    out, start = [], 0
    for i in range(parts):
        end = start + size + (1 if i < extra else 0)
        out.append(links[start:end])
        start = end
    return out


def reason(url: str) -> str:
    u = url.lower()
    if "-rnpffid" in u or "for-rent" in u:
        return "rental listing page, not a project page"
    if "-npffid" in u or "resale" in u:
        return "resale listing page, not a project page"
    if "-bcffid" in u:
        return "builder page, not a project page"
    if "-spid-" in u:
        return "single property listing, not a project page"
    return "not a 99acres project link (...-npxid-r1234)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, help="input CSV (a 'Links' / 'URL' column, or links in the first column)")
    ap.add_argument("--parts", type=int, default=7, help="number of batch files (default 7)")
    ap.add_argument("--out-dir", type=Path, help="default: <input folder>/batches")
    ap.add_argument("--names", help="comma-separated owner names, one per batch, e.g. \"Tosif,Deepak\": the files "
                                    "become <stem>_<name>.csv and --parts defaults to the number of names")
    args = ap.parse_args()
    names = [n.strip() for n in (args.names or "").split(",") if n.strip()]
    if names:
        if "--parts" in sys.argv and args.parts != len(names):
            ap.error(f"--parts {args.parts} but {len(names)} names")
        args.parts = len(names)

    raw = read_url_file(args.csv)
    good, skipped, seen = [], [], set()
    for url in raw:
        key = project_key(url)
        if not key:
            skipped.append((url, reason(url)))
        elif key in seen:
            skipped.append((url, "duplicate project"))
        else:
            seen.add(key)
            good.append(url)

    out_dir = args.out_dir or args.csv.parent / "batches"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.csv.stem.replace("_homish_project_links", "")
    batches = split(good, max(1, args.parts))
    for i, batch in enumerate(batches, 1):
        suffix = re.sub(r"[^a-z0-9]+", "-", names[i - 1].lower()).strip("-") if names else f"batch_{i}_of_{len(batches)}"
        path = out_dir / f"{stem}_{suffix}.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Links"])
            w.writerows([u] for u in batch)
        print(f"  {path}  {len(batch)} links")
    path = out_dir / f"{stem}_skipped.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Links", "reason"])
        w.writerows(skipped)
    print(f"  {path}  {len(skipped)} links (not scraped)")
    print(f"{len(raw)} links read: {len(good)} projects in {len(batches)} batches, {len(skipped)} skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
