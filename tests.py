"""Test suite. Run: python -m unittest tests   (or: python tests.py)"""

import os
import statistics
import tempfile
import unittest

from catalog import _normalize, slugify, synthetic_catalog
from db import TournamentDB
from engine import (Config, Rating, Tournament, bradley_terry, compute_narrative,
                    determine_phase, expected_score, item_stories, prune, update)
from simulate import run as simulate_run
from simulate import run_instrumented


class TestRatings(unittest.TestCase):
    def test_glickman_worked_example(self):
        # Glickman (2013), "Example of the Glicko-2 system": the canonical check.
        target = Rating(1500, 200, 0.06)
        opps = [(Rating(1400, 30), 1.0), (Rating(1550, 100), 0.0), (Rating(1700, 300), 0.0)]
        r = update(target, opps, tau=0.5)
        self.assertAlmostEqual(r.mu, 1464.06, delta=0.5)
        self.assertAlmostEqual(r.sigma, 151.52, delta=0.5)
        self.assertAlmostEqual(r.nu, 0.05999, delta=1e-4)

    def test_winner_rises_loser_falls_uncertainty_shrinks(self):
        a, b = Rating(), Rating()
        na = update(a, [(b, 1.0)])
        nb = update(b, [(a, 0.0)])
        self.assertGreater(na.mu, a.mu)
        self.assertLess(nb.mu, b.mu)
        self.assertLess(na.sigma, a.sigma)

    def test_expected_score_symmetry(self):
        a, b = Rating(1600, 50), Rating(1400, 50)
        self.assertAlmostEqual(expected_score(a, b) + expected_score(b, a), 1.0, places=9)
        self.assertGreater(expected_score(a, b), 0.5)
        self.assertAlmostEqual(expected_score(Rating(), Rating()), 0.5, places=9)


class TestBradleyTerry(unittest.TestCase):
    def test_recovers_transitive_order(self):
        ids = ["a", "b", "c", "d"]
        pairs = []
        for _ in range(20):  # a>b>c>d, fully transitive
            pairs += [("a", "b"), ("a", "c"), ("a", "d"),
                      ("b", "c"), ("b", "d"), ("c", "d")]
        bt = bradley_terry(pairs, ids)
        self.assertGreater(bt["a"], bt["b"])
        self.assertGreater(bt["b"], bt["c"])
        self.assertGreater(bt["c"], bt["d"])

    def test_empty_is_finite_and_flat(self):
        bt = bradley_terry([], ["a", "b", "c"])
        self.assertEqual(len(bt), 3)
        for v in bt.values():
            self.assertAlmostEqual(v, 0.0, places=6)

    def test_undefeated_stays_finite(self):
        # No regularization would send this to +inf; regularized MM must not.
        bt = bradley_terry([("a", "b")] * 5, ["a", "b"])
        self.assertGreater(bt["a"], bt["b"])
        self.assertTrue(all(abs(v) < 50 for v in bt.values()))


class TestDB(unittest.TestCase):
    def setUp(self):
        self.db = TournamentDB(":memory:")
        self.db.add_items([{"id": "x", "name": "X"}, {"id": "y", "name": "Y"}])

    def tearDown(self):
        self.db.close()

    def test_roundtrip(self):
        self.db.record_match("x", "y", "x", "Generic", "Blowout", phase=1)
        self.assertEqual(self.db.match_count(), 1)
        self.assertEqual(self.db.matches()[0]["winner_id"], "x")

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.db.record_match("x", "y", "x", "Generic", "Bogus")     # bad margin
        with self.assertRaises(ValueError):
            self.db.record_match("x", "y", "z", "Generic", "Blowout")   # winner not in match

    def test_context_is_free_form(self):
        # context is not enum-constrained -- any domain can label it.
        self.db.record_match("x", "y", "x", "anything goes", "Tight Choice")
        self.assertEqual(self.db.matches()[0]["context"], "anything goes")


class TestScheduler(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(top_n=5, seed_matches=3, prune_buffer=2)

    def test_phase_progression(self):
        ids = [f"s{i}" for i in range(40)]
        counts = {i: 0 for i in ids}
        active = set(ids)
        self.assertEqual(determine_phase(counts, active, self.cfg), 1)
        counts = {i: 5 for i in ids}  # past seed, big field -> sampling
        self.assertEqual(determine_phase(counts, active, self.cfg), 2)
        active = set(ids[:6])  # narrowed to the gauntlet pool -> gauntlet
        self.assertEqual(determine_phase(counts, active, self.cfg), 3)

    def _boundary_field(self):
        # 7 safe items (mu 1840-1900) define the cut threshold (~1840); the rest
        # sit below it. Two items share a low mu of 1700 but differ in certainty.
        ids = [f"s{i}" for i in range(40)]
        ratings = {f"s{k}": Rating(1900 - k * 10, 30) for k in range(7)}
        for k in range(7, 40):
            ratings[f"s{k}"] = Rating(1600, 30)
        ratings["dud"] = Rating(1700, 20)         # confidently mid -> hopeless
        ratings["contender"] = Rating(1700, 200)  # unlucky -> still in the hunt
        ids += ["dud", "contender"]
        counts = {i: 6 for i in ids}
        return ids, ratings, counts

    def test_prune_benches_confident_dud(self):
        ids, ratings, counts = self._boundary_field()
        self.assertIn("dud", prune(ratings, counts, set(ids), self.cfg))

    def test_prune_spares_unlucky_contender(self):
        # Same low mu as the dud, but high sigma -> high UCB -> must survive.
        # This is the early-loss-trap defense.
        ids, ratings, counts = self._boundary_field()
        self.assertNotIn("contender", prune(ratings, counts, set(ids), self.cfg))


class TestCatalog(unittest.TestCase):
    def test_slugify_and_dedup(self):
        out = _normalize([{"name": "Two Step"}, {"name": "Two Step"}])
        self.assertEqual(out[0]["id"], "two-step")
        self.assertNotEqual(out[0]["id"], out[1]["id"])

    def test_normalize_accepts_bare_strings(self):
        out = _normalize(["Alpha", "Beta"])
        self.assertEqual([o["name"] for o in out], ["Alpha", "Beta"])

    def test_synthetic_size_and_shape(self):
        cat = synthetic_catalog(120)
        self.assertEqual(len(cat), 120)
        self.assertEqual(set(cat[0]), {"id", "name"})


class TestEndToEnd(unittest.TestCase):
    def test_recovers_top_n_cheaply(self):
        r = simulate_run(n=150, seed=1)
        self.addCleanup(r["tournament"].db.close)
        # Bradley-Terry should recover most of the true Top-50...
        self.assertGreaterEqual(r["recall_bt"], 0.78)
        self.assertGreaterEqual(r["recall_mu"], 0.76)
        # ...for a fraction of a full round-robin.
        self.assertLess(r["matches"], r["round_robin"] * 0.6)

    def test_narrative_has_all_archetypes(self):
        r = simulate_run(n=150, seed=2)
        t = r["tournament"]
        self.addCleanup(t.db.close)
        nar = compute_narrative(t.db.matches(), t.ratings, t.bradley_terry(), t.cfg)
        for key in ("bracket_buster", "heartbreak_bubble", "giant_slayer", "consensus_anchor"):
            self.assertIn(key, nar)

    def test_item_stories_shape(self):
        r = simulate_run(n=120, seed=3)
        t = r["tournament"]
        self.addCleanup(t.db.close)
        stories = t.stories(limit=10)
        self.assertEqual(len(stories), 10)
        self.assertEqual(stories[0]["rank"], 1)
        for s in stories:
            self.assertIn("blurb", s)
            self.assertIn("beat", s)
            self.assertIn("lost_to", s)
            self.assertIn("name", s)


class TestRequirements(unittest.TestCase):
    """The two design properties, on a synthetic catalog with ground truth."""

    def test_req1_early_losses_do_not_doom(self):
        # A true rank-8 item is FORCED to lose its first 3 matches to the true
        # top 3. It must still be re-examined (not starved) and finish well.
        ranks, min_games = [], []
        for seed in range(5):
            r = run_instrumented(n=140, seed=seed, cfg=Config(top_n=75),
                                 inject_giant=8, max_votes=1100)
            r["tournament"].db.close()
            ranks.append(r["giant_rank"])
            min_games.append(r["giant_games"])
        # Mechanism guarantee: every run re-examines the giant far beyond its 3 losses.
        self.assertGreaterEqual(min(min_games), 6)
        # Outcome (noisy): typically recovers into the top band, never doomed to the cellar.
        self.assertLessEqual(statistics.median(ranks), 60)

    def test_req2_cream_rises_not_the_middle(self):
        r = run_instrumented(n=140, seed=0, cfg=Config(top_n=75), max_votes=1100)
        r["tournament"].db.close()
        # Votes concentrate on the true top, not the settled middle...
        self.assertGreater(r["top_games"], r["mid_games"] * 1.3)
        # ...and the cream is recovered.
        self.assertGreaterEqual(r["recall"][10], 0.5)


class TestResumeAndUndo(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "t.db")

    def test_resume_restores_state(self):
        db = TournamentDB(self.path)
        db.add_items(synthetic_catalog(20))
        t = Tournament(db, Config(top_n=5))
        for _ in range(15):
            m = t.next_match()
            t.record_vote(m[0], m[1], m[0])
        before = {iid: round(r.mu, 4) for iid, r, *_ in t.standings()}
        n = db.match_count()
        db.close()
        # Re-open the same file: state must come back intact.
        db2 = TournamentDB(self.path)
        t2 = Tournament(db2, Config(top_n=5))
        self.addCleanup(db2.close)
        self.assertEqual(db2.match_count(), n)
        after = {iid: round(r.mu, 4) for iid, r, *_ in t2.standings()}
        self.assertEqual(before, after)

    def test_undo_removes_last_vote(self):
        db = TournamentDB(":memory:")
        self.addCleanup(db.close)
        db.add_items(synthetic_catalog(20))
        t = Tournament(db, Config(top_n=5))
        for _ in range(8):
            m = t.next_match()
            t.record_vote(m[0], m[1], m[0])
        n = db.match_count()
        total_before = sum(t.counts.values())
        t.undo_last()
        self.assertEqual(db.match_count(), n - 1)
        self.assertEqual(sum(t.counts.values()), total_before - 2)  # one match = two items


if __name__ == "__main__":
    unittest.main(verbosity=2)
