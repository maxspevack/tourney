"""Dead-simple voting TUI. Press 1 or 2. That's it.

    python tui.py yourlist.txt              # vote; saved to yourlist.db
    python tui.py yourlist.txt --top 75 --title "My Ranking"

Every vote is written to the database immediately, so you can quit any time and
pick up exactly where you left off -- just run the same command again. Vote in
as many small batches as you like.
"""

import argparse
import os
import sys

from catalog import load_catalog
from db import TournamentDB
from engine import Config, Tournament

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(HERE, "example.txt")
CLEAR = "\033[2J\033[H"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[32m"
RESET = "\033[0m"


def getch():
    """Read one keypress without waiting for Enter (falls back to a line read)."""
    try:
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)            # char-at-a-time, signals still work
            ch = os.read(fd, 1)          # raw fd read -- no buffering surprises
            return ch.decode(errors="ignore")
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except (ImportError, OSError):
        line = sys.stdin.readline()
        return line[:1] if line else "q"


def bootstrap(db_path, input_path, top_n):
    db = TournamentDB(db_path)
    if not db.item_ids():
        items = load_catalog(input_path)
        db.add_items(items)
        print(f"Started a new tournament: {len(items)} items from {input_path}")
    return Tournament(db, Config(top_n=top_n)), {it["id"]: it["name"] for it in db.items()}


def render(t, names, title, target, a, b, msg=""):
    votes = t.db.match_count()
    active = sum(1 for *_, act in t.standings() if act)
    bar = f"vote #{votes + 1}   phase {t.current_phase()}   {active} still in contention   (~{target} suggested)"
    out = [CLEAR, f"{BOLD}{title}{RESET}   {DIM}{bar}{RESET}", "",
           f"   {BOLD}[1]{RESET}  {names.get(a, a)}",
           f"   {BOLD}[2]{RESET}  {names.get(b, b)}", "",
           f"   {DIM}1/2 pick  ·  s skip  ·  u undo  ·  l standings  ·  q save & quit{RESET}"]
    if msg:
        out += ["", f"   {GREEN}{msg}{RESET}"]
    sys.stdout.write("\n".join(out) + "\n\n > ")
    sys.stdout.flush()


def show_standings(t, names):
    rows = t.standings()
    sys.stdout.write(CLEAR + f"{BOLD}Standings{RESET}  (live mu; the real ranking is computed at the end)\n\n")
    for rank, (iid, rt, count, active) in enumerate(rows[:30], 1):
        cut = f"  {DIM}---- cutoff ----{RESET}\n" if rank == t.cfg.top_n + 1 else ""
        flag = "" if active else f"  {DIM}benched{RESET}"
        sys.stdout.write(f"{cut}  {rank:>3}. {names.get(iid, iid):<34} {rt.mu:>5.0f} ±{rt.sigma:>3.0f}  {count:>3}g{flag}\n")
    sys.stdout.write(f"\n  {DIM}press any key to keep voting{RESET}")
    sys.stdout.flush()
    getch()


def main():
    p = argparse.ArgumentParser(description="Vote in a tournament. Press 1 or 2.")
    p.add_argument("input", nargs="?", default=DEFAULT_INPUT,
                   help="catalog file (.txt/.csv/.json). Default: a small bundled example.")
    p.add_argument("--db", default=None,
                   help="database path (default: <input-name>.db in the current directory)")
    p.add_argument("--title", default=None, help="title shown in the UI")
    p.add_argument("--top", type=int, default=50, help="leaderboard cutoff to resolve")
    args = p.parse_args()

    stem = os.path.splitext(os.path.basename(args.input))[0]
    db_path = args.db or (stem + ".db")
    title = args.title or stem

    t, names = bootstrap(db_path, args.input, args.top)
    target = max(args.top * 6, len(names) * 5)  # a rough "you'll want about this many votes"
    if t.db.match_count():
        print(f"Resuming: {t.db.match_count()} votes already cast in {db_path}.")

    msg = ""
    while True:
        m = t.next_match()
        if m is None:
            sys.stdout.write(CLEAR + f"{BOLD}Tournament complete.{RESET} The top band is settled.\n"
                             f"Run:  python report.py {db_path}\n")
            break
        a, b = m
        render(t, names, title, target, a, b, msg)
        msg = ""
        ch = getch()
        if ch in ("q", "\x03", "\x04"):  # q, Ctrl-C, Ctrl-D
            break
        elif ch == "1":
            t.record_vote(a, b, a)
        elif ch == "2":
            t.record_vote(a, b, b)
        elif ch == "s":
            msg = "skipped"
        elif ch == "u":
            removed = t.undo_last()
            msg = "undid last vote" if removed else "nothing to undo"
        elif ch == "l":
            show_standings(t, names)

    sys.stdout.write(f"\nSaved {t.db.match_count()} votes to {db_path}. See you next batch.\n")


if __name__ == "__main__":
    main()
