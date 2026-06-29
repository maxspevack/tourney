# tourney

Rank any list of things by voting on head-to-head matchups, two at a time. Feed
it a file of items, press `1` or `2` a few hundred times, and get a ranking out
the other end, plus a data-driven story of how each item placed.

It is built to resist the two ways naive ranking goes wrong:

1. **An early loss does not eliminate a good item.** An item that happens to draw
   strong opponents early stays alive. The engine tracks *who* you lost to and
   keeps re-examining you; a global pass at the end forgives losses to eventual
   champions (the same idea as strength-of-schedule in sports).
2. **Effort concentrates on the top, not the middle.** As votes accrue, the engine
   spends them sorting the leaders instead of splitting hairs deep in the pack.

Pure Python standard library. **No dependencies** – no `pip install`, no venv.
Needs Python 3.9 or newer.

## Quick start

```bash
# vote on the bundled example (14 programming languages)
python tui.py example.txt

# ...press 1 or 2. quit with q. run the same command again to resume.

# when you have voted enough, see the ranking and the story
python report.py example.db
```

`python tui.py` with no argument uses the bundled `example.txt`. To rank your own
things, put them in a file and point the tool at it:

```bash
python tui.py my-list.txt          # creates my-list.db
python report.py my-list.txt       # reads my-list.db
```

That is the whole loop. Every vote is written to the database the moment you cast
it, so you can stop and resume across as many sittings as you like.

## Input format

Pick whichever is easiest. An item is a name plus an optional id.

**`.txt`** – one item name per line:

```
Python
JavaScript
Rust
```

**`.csv`** – a header row with a `name` column; optional `id`:

```csv
name,id
Python,py
JavaScript,js
```

**`.json`** – a list of strings, a list of objects, or `{"items": [...]}`:

```json
["Python", "JavaScript", "Rust"]
```
```json
[{"name": "Python", "id": "py"}, {"name": "JavaScript"}]
```

If you do not supply an `id`, one is derived from the name (and de-duplicated when
two names collide: `foo`, `foo-1`, `foo-2`). Ids are how matches are stored, so a
stable id lets you rename a display label later without losing its history.

## Voting (the TUI)

```
example   vote #37   phase 2   12 still in contention   (~84 suggested)

   [1]  Rust
   [2]  Go

   1/2 pick  ·  s skip  ·  u undo  ·  l standings  ·  q save & quit
```

- `1` / `2` – pick the winner.
- `s` – skip; no vote is recorded and you get a different matchup.
- `u` – undo the last vote, for fast-finger mistakes.
- `l` – peek at the live standings.
- `q` – save and quit. Re-run the same command to continue.

How many votes? Roughly five per item settles a solid top tier; more sharpens it.
Nothing forces you to "finish" – the standings and the report work at any point,
and there is no penalty for voting in small batches.

Options: `--title "My Ranking"`, `--top N` (the leaderboard cutoff you care about,
default 50), `--db PATH` (default `<input-name>.db` in the current directory).

## Reading the results

```bash
python report.py my-list.db            # ranked scoreboard, one-line story per item
python report.py my-list.db --json     # structured facts: record, who it beat, who
                                        #   beat it, strength of schedule, biggest upset
python report.py my-list.db --limit 75 # show more ranks
```

`report.py` also accepts the input file and derives the db name, so
`python report.py my-list.txt` reads `my-list.db`. If the db does not exist yet,
it prints a one-line error telling you to vote first.

The `--json` output is the raw material for a written narrative – hand it to a
person or a language model and you get the story of *why* each item placed where
it did, drawn from its actual matchups.

## How it works

Each item carries three numbers, a Glicko-2 rating:

| | |
|---|---|
| **mu** | estimated quality |
| **sigma** | uncertainty |
| **nu** | volatility |

- **Phase 1, seeding.** Every item gets a few matches, least-played first. Nothing
  is pruned; everyone earns a baseline with high uncertainty.
- **Phase 2 and 3, active sampling.** The engine pairs rating-adjacent items (the
  informative, near-50/50 matchups) and ranks who to feature by
  **UCB = mu + c·sigma**, not by mu alone. An uncertain early-loser keeps a high
  optimistic score and stays in contention (defense #1), while an item that is
  *confidently* mediocre drops out of focus (defense #2). A `top_bias` pulls votes
  toward the top; an `explore_frac` reserves some votes to re-examine the
  least-tested contender.
- **Bradley-Terry MLE.** When you stop, a global maximum-likelihood pass re-ranks
  everyone from the full match record, back-propagating strength of schedule. This
  is what lifts the item that lost only to eventual champions – the 8-4 team with a
  brutal schedule that outranks the 11-1 team that played nobody.

The knobs live in `Config` (`engine.py`); the defaults `ucb_c=3.0`,
`top_bias=1.0`, `explore_frac=0.35` were set on a synthetic 169-item stress test.

Read the result as **tiers, not exact seat numbers.** Where your own preferences
are genuinely a coin-flip, the engine reports near-ties – close ratings, overlapping
uncertainty – rather than inventing an order.

## Bring your own list

Rank anything you can express an A-over-B preference about: albums, films, board
games, restaurants, job candidates, logo options. The bundled `example.txt` (14
programming languages) is the only sample shipped; replace it with your own file
and the rest of the loop is identical.

## Optional: browser app

A minimal browser interface is included for people who prefer clicking, and for
browsing the leaderboard and the story pages:

```bash
TOURNEY_INPUT=my-list.txt TOURNEY_DB=my-list.db TOURNEY_TITLE="My Ranking" python web.py
# open http://127.0.0.1:8000
```

The TUI is the primary way to vote; the web app is a convenience.

## Verify

```bash
python -m unittest tests      # 22 tests: ratings, MLE, scheduler, both design
                              #   guarantees, resume, undo (~25s)
python simulate.py 169 7      # synthetic run: recovers a known Top-N from far
                              #   fewer matches than a round-robin, and prints why
```

On seed 7, `simulate.py 169 7` plays 3,042 matches against a 14,196-match
round-robin (79% fewer) and recovers 84% of the true Top-50. The simulation's vote
model is deliberately noisy, a stress test; real human votes separate more cleanly,
so real-world results are sharper than the simulation.

## Layout

| File | Purpose |
|---|---|
| `engine.py` | ratings (Glicko-2), Bradley-Terry MLE, scheduler, narrative facts |
| `db.py` | SQLite storage; the recorded matches are the source of truth |
| `catalog.py` | input loader (`.txt` / `.csv` / `.json`) |
| `tui.py` | the voting interface |
| `report.py` | scoreboard plus per-item story facts (`--json`) |
| `web.py` | optional browser app |
| `simulate.py` | synthetic verification run |
| `tests.py` | `python -m unittest tests` |
| `example.txt` | the bundled 14-item example |

MIT licensed. Copyright (c) 2026 Max Spevack.
