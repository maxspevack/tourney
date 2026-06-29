"""Pluggable catalog loader. Point the tool at your own list of items.

Each item is an id plus a display name. Supported input formats:

  .txt  : one item name per line (blank lines ignored). The simplest option.
  .csv  : header row with a `name` column; optional `id` column.
  .json : a list of strings, a list of {"name", "id"?} objects, or
          {"items": [...]} wrapping either.

If an item has no explicit id, one is derived by slugifying its name and
de-duplicating collisions. `synthetic_catalog(n)` builds a placeholder list for
tests and demos.
"""

import csv
import json
import re


def slugify(text):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "item"


def _normalize(rows):
    """rows: iterable of dicts (with `name`, optional `id`) or bare strings."""
    out, seen = [], {}
    for row in rows:
        if isinstance(row, str):
            row = {"name": row}
        name = (row.get("name") or row.get("title") or "").strip()  # accept legacy `title`
        if not name:
            continue
        raw_id = row.get("id")
        iid = (str(raw_id).strip() if raw_id not in (None, "") else "") or slugify(name)
        if iid in seen:  # disambiguate collisions
            seen[iid] += 1
            iid = f"{iid}-{seen[iid]}"
        else:
            seen[iid] = 0
        out.append({"id": iid, "name": name})
    return out


def load_catalog(path):
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        rows = data["items"] if isinstance(data, dict) else data
    elif path.endswith(".txt"):
        with open(path) as f:
            rows = [line.strip() for line in f if line.strip()]
    else:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    items = _normalize(rows)
    if not items:
        raise ValueError(f"no usable items found in {path}")
    return items


def synthetic_catalog(n=150):
    """Deterministic placeholder catalog of n items, for tests and demos."""
    return [{"id": f"item-{i:03d}", "name": f"Item {i:03d}"} for i in range(1, n + 1)]


def write_csv(items, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "name"])
        w.writeheader()
        w.writerows(items)
