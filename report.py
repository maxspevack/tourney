"""Final scoreboard + per-item story facts.

    python report.py yourlist.db          # human-readable scoreboard
    python report.py yourlist.txt         # same -- derives yourlist.db
    python report.py yourlist.db --json   # structured facts (for analysis/narration)
    python report.py yourlist.db --limit 75

Reads the saved tournament database, runs the global Bradley-Terry pass, and
prints the ranking with each item's record, signature wins/losses, strength of
schedule, and archetype. The JSON form is the raw material for a written story.
"""

import argparse
import json
import os

from db import TournamentDB
from engine import Config, Tournament


def db_path_for(target):
    """Accept either a .db file or the input file it was built from."""
    if target.endswith(".db"):
        return target
    return os.path.splitext(os.path.basename(target))[0] + ".db"


def main():
    p = argparse.ArgumentParser(description="Show the final scoreboard and stories.")
    p.add_argument("target", nargs="?", default="example.db",
                   help="the .db file, or the input file it was built from")
    p.add_argument("--top", type=int, default=50, help="leaderboard cutoff")
    p.add_argument("--limit", type=int, default=None, help="ranks to show (default: top band)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    db_path = db_path_for(args.target)
    if not os.path.exists(db_path):
        raise SystemExit(f"no database at {db_path!r} -- run tui.py first, or pass the right path")
    title = os.path.splitext(os.path.basename(db_path))[0]

    db = TournamentDB(db_path)
    t = Tournament(db, Config(top_n=args.top))
    limit = args.limit or args.top
    stories = t.stories(limit=limit)
    archetypes = t.narrative()
    names = {it["id"]: it["name"] for it in db.items()}

    if args.json:
        print(json.dumps({"votes": db.match_count(), "top_n": args.top,
                          "archetypes": archetypes, "stories": stories}, indent=2))
        return

    print(f"\n{title} -- {db.match_count()} votes recorded\n" + "=" * 60)
    for s in stories:
        cut = "  ---------- cutoff ----------\n" if s["rank"] == args.top + 1 else ""
        print(f"{cut}{s['rank']:>3}. {s['name']:<34} {s['record']:>7}  [{s['tag']}]")
        print(f"     {s['blurb']}")

    if archetypes:
        print("\nGlobal highlights\n" + "-" * 60)
        for key, info in archetypes.items():
            label = key.replace("_", " ").title()
            iid = info.get("item_id") or info.get("winner_id")
            print(f"  {label}: {names.get(iid, iid)}")
    print()


if __name__ == "__main__":
    main()
