"""Optional browser voting app -- pure stdlib http.server, zero dependencies.

    TOURNEY_INPUT=yourlist.txt python web.py     # serves http://127.0.0.1:8000

Presents one matchup at a time with a margin control, records the vote, updates
the live ratings, and exposes a leaderboard and the narrative story page. State
lives in tournament.db (override with TOURNEY_DB); the title comes from
TOURNEY_TITLE. The TUI (tui.py) is the primary way to vote; this is for browsing.
"""

import html
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from catalog import load_catalog, synthetic_catalog
from db import MARGINS, TournamentDB
from engine import Config, Tournament

LOCK = threading.Lock()
TOURNEY = None
NAMES = {}
TITLE = "Tournament"

_CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif;
max-width:760px;margin:2rem auto;padding:0 1rem;color:#13161b;background:#fafafa}
h1{font-size:1.4rem}.bar{color:#555;font-size:.9rem;margin-bottom:1.5rem}
.match{display:flex;gap:1rem;margin:1.5rem 0}
.item{flex:1;border:1px solid #ddd;border-radius:10px;padding:1.2rem;background:#fff;text-align:center}
.item h2{font-size:1.1rem;margin:.2rem 0}
button{font-size:1rem;padding:.6rem 1rem;border:0;border-radius:8px;cursor:pointer}
.vote{background:#0b8759;color:#fff;width:100%;margin-top:1rem}
select{font-size:1rem;padding:.4rem}
table{border-collapse:collapse;width:100%}td,th{padding:.35rem .6rem;border-bottom:1px solid #eee;text-align:left}
.r{text-align:right}a{color:#0074ab}.cut{border-top:2px solid #fa862e}
nav{margin-bottom:1rem}nav a{margin-right:1rem}
"""


def _page(body):
    return (f"<!doctype html><meta charset=utf-8><title>{_esc(TITLE)}</title>"
            f"<style>{_CSS}</style>"
            f"<nav><a href='/'>Vote</a><a href='/leaderboard'>Leaderboard</a>"
            f"<a href='/story'>The Story</a></nav>{body}")


def _esc(s):
    return html.escape(str(s))


def _options(values):
    return "".join(f"<option>{_esc(v)}</option>" for v in values)


def _progress():
    t = TOURNEY
    active = sum(1 for *_, a in t.standings() if a)
    return (f"Phase {t.current_phase()} &middot; {t.db.match_count()} votes &middot; "
            f"{active} items still in contention &middot; top {t.cfg.top_n}")


def render_match():
    t = TOURNEY
    m = t.next_match()
    if m is None:
        return _page("<h1>Tournament complete</h1>"
                     "<p>The top band is locked. Read <a href='/story'>The Story</a> "
                     "or browse the <a href='/leaderboard'>Leaderboard</a>.</p>")
    a, b = m

    def card(iid):
        return (f"<div class=item><h2>{_esc(NAMES.get(iid, iid))}</h2>"
                f"<button class=vote name=winner value='{_esc(iid)}'>Pick this</button></div>")

    body = (f"<h1>Which is better?</h1><div class=bar>{_progress()}</div>"
            f"<form method=post action=/vote>"
            f"<input type=hidden name=a value='{_esc(a)}'>"
            f"<input type=hidden name=b value='{_esc(b)}'>"
            f"<div class=match>{card(a)}{card(b)}</div>"
            f"<p>Margin: <select name=margin>{_options(MARGINS)}</select></p>"
            f"</form>")
    return _page(body)


def render_leaderboard():
    t = TOURNEY
    rows = []
    for rank, (iid, r, count, active) in enumerate(t.standings(), 1):
        cls = " class=cut" if rank == t.cfg.top_n + 1 else ""
        flag = "" if active else " &middot; benched"
        rows.append(f"<tr{cls}><td class=r>{rank}</td><td>{_esc(NAMES.get(iid, iid))}</td>"
                    f"<td class=r>{r.mu:.0f}</td><td class=r>&plusmn;{r.sigma:.0f}</td>"
                    f"<td class=r>{count}</td><td>{flag}</td></tr>")
    body = (f"<h1>Leaderboard</h1><div class=bar>{_progress()}</div>"
            f"<table><tr><th>#</th><th>Item</th><th class=r>mu</th>"
            f"<th class=r>sigma</th><th class=r>votes</th><th></th></tr>"
            f"{''.join(rows)}</table>")
    return _page(body)


def render_story():
    t = TOURNEY
    if t.db.match_count() == 0:
        return _page("<h1>No story yet</h1><p>Cast some votes first.</p>")
    blurbs = {
        "bracket_buster": ("The Bracket Buster",
                           "Modest win-rate, but the global solver lifts it into the top tier -- it lost only to eventual champions."),
        "heartbreak_bubble": ("The Heartbreak Bubble",
                              "The gatekeeper just below the cut. The sampler fought over this one the longest."),
        "giant_slayer": ("The Giant Slayer",
                         "The single most improbable upset of the whole tournament."),
        "consensus_anchor": ("The Consensus Anchor",
                            "Lowest volatility in the pool -- beats everything below it, loses to everything above."),
    }
    nar = t.narrative()
    parts = ["<h1>The Story</h1>"]
    for key, (label, desc) in blurbs.items():
        info = nar.get(key)
        if not info:
            continue
        iid = info.get("item_id") or info.get("winner_id")
        line = f"<h2>{label}: {_esc(NAMES.get(iid, iid))}</h2><p>{desc}</p>"
        if key == "giant_slayer":
            loser = info["loser_id"]
            line += (f"<p>Beat <b>{_esc(NAMES.get(loser, loser))}</b> "
                     f"at a modeled {info['win_probability']:.1%} chance "
                     f"({_esc(info['margin'])}).</p>")
        details = ", ".join(f"{k}={v}" for k, v in info.items()
                            if k not in ("item_id", "winner_id", "loser_id"))
        parts.append(line + f"<div class=bar>{_esc(details)}</div>")
    return _page("".join(parts))


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, status=200):
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        with LOCK:
            if path == "/":
                self._send(render_match())
            elif path == "/leaderboard":
                self._send(render_leaderboard())
            elif path == "/story":
                self._send(render_story())
            else:
                self._send(_page("<h1>Not found</h1>"), 404)

    def do_POST(self):
        if urlparse(self.path).path != "/vote":
            return self._send(_page("<h1>Not found</h1>"), 404)
        length = int(self.headers.get("Content-Length", 0))
        form = parse_qs(self.rfile.read(length).decode())
        a = form.get("a", [""])[0]
        b = form.get("b", [""])[0]
        winner = form.get("winner", [""])[0]
        margin = form.get("margin", ["Tight Choice"])[0]
        with LOCK:
            try:
                TOURNEY.record_vote(a, b, winner, "Generic", margin)
            except ValueError:
                pass  # stale/garbled submit -- just re-present the next match
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def log_message(self, *args):
        pass  # quiet


def build_tournament():
    db_path = os.environ.get("TOURNEY_DB", "tournament.db")
    db = TournamentDB(db_path)
    if not db.item_ids():
        src = os.environ.get("TOURNEY_INPUT")
        items = load_catalog(src) if src else synthetic_catalog(150)
        db.add_items(items)
        print(f"loaded {len(items)} items into {db_path}"
              + (f" from {src}" if src else " (synthetic placeholder catalog)"))
    global TOURNEY, NAMES, TITLE
    TOURNEY = Tournament(db, Config(top_n=int(os.environ.get("TOURNEY_TOP", 50))))
    NAMES = {it["id"]: it["name"] for it in db.items()}
    TITLE = os.environ.get("TOURNEY_TITLE", "Tournament")


def main():
    build_tournament()
    host, port = "127.0.0.1", int(os.environ.get("PORT", 8000))
    print(f"serving http://{host}:{port}  (Ctrl-C to stop)")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
