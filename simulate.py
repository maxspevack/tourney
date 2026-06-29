"""Synthetic verification + demo.

Assigns every item a hidden 'true quality', plays the whole tournament with
simulated votes, then checks that the engine recovers the true Top-N using far
fewer matches than a full round-robin. This is the headline correctness test;
run it directly for a readable report.

    python simulate.py [n_items] [seed]
"""

import math
import random
import sys

from catalog import synthetic_catalog
from db import TournamentDB
from engine import Config, Tournament


def simulate_vote(theta_a, theta_b, rng):
    """Logistic (Bradley-Terry) vote with a margin keyed to the quality gap."""
    diff = theta_a - theta_b
    a_wins = rng.random() < 1.0 / (1.0 + math.exp(-diff))
    gap = abs(diff)
    margin = "Blowout" if gap > 2.0 else "Tight Choice" if gap > 0.7 else "Coin Flip"
    return a_wins, "Generic", margin


def run(n=150, seed=0, cfg=None, max_votes=None):
    rng = random.Random(seed)
    items = synthetic_catalog(n)
    theta = {it["id"]: rng.gauss(0.0, 1.0) for it in items}

    db = TournamentDB(":memory:")
    db.add_items(items)
    t = Tournament(db, cfg or Config(), seed=seed)

    while True:
        if max_votes and db.match_count() >= max_votes:
            break
        m = t.next_match()
        if m is None:
            break
        a, b = m
        a_wins, ctx, margin = simulate_vote(theta[a], theta[b], rng)
        t.record_vote(a, b, a if a_wins else b, ctx, margin)

    k = t.cfg.top_n
    true_top = set(sorted(theta, key=theta.get, reverse=True)[:k])
    mu_top = [s for s, *_ in t.standings()[:k]]
    bt = t.bradley_terry()
    bt_top = sorted(bt, key=bt.get, reverse=True)[:k]
    round_robin = n * (n - 1) // 2
    played = db.match_count()

    return {
        "n": n, "top_n": k, "matches": played, "round_robin": round_robin,
        "savings": 1.0 - played / round_robin,
        "recall_mu": len(true_top & set(mu_top)) / k,
        "recall_bt": len(true_top & set(bt_top)) / k,
        "active_remaining": sum(1 for *_, a in t.standings() if a),
        "tournament": t, "theta": theta,
    }


def run_instrumented(n=169, seed=0, cfg=None, max_votes=1500, inject_giant=None):
    """Like run(), but with ground truth and optional adversarial injection.

    inject_giant: a true rank (1-based) whose item is forced to LOSE its first
    three matches to the true top three -- the early-loss-trap stress test.
    Returns recall at several tiers, the giant's final rank and match count, and
    average matches for true-top vs true-middle items (the focus check).
    """
    rng = random.Random(seed)
    items = synthetic_catalog(n)
    theta = {it["id"]: rng.gauss(0.0, 1.0) for it in items}
    truth = sorted(theta, key=theta.get, reverse=True)
    db = TournamentDB(":memory:")
    db.add_items(items)
    t = Tournament(db, cfg or Config(top_n=75), seed=seed)

    giant = truth[inject_giant - 1] if inject_giant else None
    if giant:
        for champ in truth[:3]:
            t.record_vote(giant, champ, champ, "Generic", "Tight Choice")

    while db.match_count() < max_votes:
        m = t.next_match()
        if m is None:
            break
        a, b = m
        a_wins, ctx, margin = simulate_vote(theta[a], theta[b], rng)
        t.record_vote(a, b, a if a_wins else b, ctx, margin)

    bt = t.bradley_terry()
    pred = sorted(bt, key=bt.get, reverse=True)
    pred_rank = {s: i + 1 for i, s in enumerate(pred)}

    def recall(k):
        return len(set(truth[:k]) & set(pred[:k])) / k

    return {
        "tournament": t, "theta": theta, "truth": truth,
        "recall": {k: recall(k) for k in (10, 25, 50, 75)},
        "giant_rank": pred_rank[giant] if giant else None,
        "giant_games": t.counts[giant] if giant else None,
        "top_games": sum(t.counts[s] for s in truth[:25]) / 25,
        "mid_games": sum(t.counts[s] for s in truth[100:130]) / 30,
        "votes": db.match_count(),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    r = run(n, seed)
    t = r["tournament"]
    names = {it["id"]: it["name"] for it in t.db.items()}

    print(f"\nBayesian Swiss Tournament -- simulation (n={n}, seed={seed})")
    print("=" * 64)
    print(f"matches played     : {r['matches']}  "
          f"(round-robin would be {r['round_robin']} -> {r['savings']:.0%} fewer)")
    print(f"items still active : {r['active_remaining']}")
    print(f"Top-{r['top_n']} recall vs. truth:  online mu = {r['recall_mu']:.0%}   "
          f"Bradley-Terry = {r['recall_bt']:.0%}")

    print("\nNarrative archetypes")
    print("-" * 64)
    for key, info in t.narrative().items():
        label = key.replace("_", " ").title()
        iid = info.get("item_id") or info.get("winner_id")
        print(f"  {label:18s}: {names.get(iid, iid)}")
        for k2, v2 in info.items():
            if k2 not in ("item_id", "winner_id"):
                print(f"      {k2}: {v2}")
    print()


if __name__ == "__main__":
    main()
