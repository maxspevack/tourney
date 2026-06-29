"""SQLite storage for a tournament. Matches are the source of truth; the ratings
table is a maintained cache so the apps can read standings fast.

An item is just an id and a display name. Each match records the two item ids,
the winner, an optional free-form `context` label, a `margin`, the phase it was
cast in, and a timestamp. `margin` is constrained to a small generic vocabulary;
`context` is free text (defaults to "Generic") so any domain can use it.
"""

import sqlite3
import uuid
from datetime import datetime, timezone

MARGINS = ("Blowout", "Tight Choice", "Coin Flip")
DEFAULT_CONTEXT = "Generic"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id   TEXT PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS matches (
    match_id   TEXT PRIMARY KEY,
    item_a_id  TEXT NOT NULL,
    item_b_id  TEXT NOT NULL,
    winner_id  TEXT NOT NULL,
    context    TEXT NOT NULL,
    margin     TEXT NOT NULL,
    phase      INTEGER NOT NULL DEFAULT 0,
    timestamp  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ratings (
    item_id     TEXT PRIMARY KEY,
    mu          REAL NOT NULL,
    sigma       REAL NOT NULL,
    nu          REAL NOT NULL,
    match_count INTEGER NOT NULL DEFAULT 0,
    active      INTEGER NOT NULL DEFAULT 1
);
"""


class TournamentDB:
    def __init__(self, path=":memory:"):
        # check_same_thread=False: the web app is threaded; writes are serialized
        # by a lock in the app layer, so cross-thread reuse is safe here.
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # --- items ---
    def add_items(self, items):
        """items: iterable of dicts with keys id, name."""
        self.conn.executemany(
            "INSERT OR IGNORE INTO items (id, name) VALUES (?,?)",
            [(it["id"], it["name"]) for it in items],
        )
        self.conn.commit()

    def items(self):
        return [dict(r) for r in self.conn.execute("SELECT * FROM items ORDER BY id")]

    def item_ids(self):
        return [r["id"] for r in self.conn.execute("SELECT id FROM items ORDER BY id")]

    # --- matches ---
    def record_match(self, a, b, winner, context=DEFAULT_CONTEXT, margin="Tight Choice",
                     phase=0, timestamp=None):
        if margin not in MARGINS:
            raise ValueError(f"bad margin {margin!r}; expected one of {MARGINS}")
        if winner not in (a, b):
            raise ValueError("winner must be item_a_id or item_b_id")
        mid = str(uuid.uuid4())
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT INTO matches VALUES (?,?,?,?,?,?,?,?)",
            (mid, a, b, winner, context or DEFAULT_CONTEXT, margin, phase, ts),
        )
        self.conn.commit()
        return mid

    def matches(self):
        return [dict(r) for r in self.conn.execute("SELECT * FROM matches ORDER BY timestamp")]

    def match_count(self):
        return self.conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]

    def delete_last_match(self):
        """Remove the most recently inserted match (used by undo)."""
        row = self.conn.execute("SELECT * FROM matches ORDER BY rowid DESC LIMIT 1").fetchone()
        if not row:
            return None
        self.conn.execute("DELETE FROM matches WHERE match_id=?", (row["match_id"],))
        self.conn.commit()
        return dict(row)

    # --- ratings cache ---
    def set_rating(self, item_id, mu, sigma, nu, match_count, active):
        self.conn.execute(
            "INSERT INTO ratings VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(item_id) DO UPDATE SET "
            "mu=excluded.mu, sigma=excluded.sigma, nu=excluded.nu, "
            "match_count=excluded.match_count, active=excluded.active",
            (item_id, mu, sigma, nu, match_count, int(active)),
        )
        self.conn.commit()

    def ratings(self):
        return {r["item_id"]: dict(r) for r in self.conn.execute("SELECT * FROM ratings")}

    def close(self):
        self.conn.close()
