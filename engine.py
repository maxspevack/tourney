"""The tournament engine: ratings, scheduling, MLE, and narrative.

Each item tracks three numbers, a modified Glicko-2 system:
    mu    -> latent quality (Glicko rating, ~1500 scale)
    sigma -> system uncertainty (Glicko rating deviation, "RD")
    nu    -> volatility (Glicko-2 volatility)

The online ratings drive scheduling and pruning while votes stream in. After the
tournament concludes, a global Bradley-Terry MLE pass re-ranks every item from
the full match record, retroactively crediting strength of schedule.
"""

import math
import random
from dataclasses import dataclass

# ----------------------------------------------------------------------------
# Configuration  (a handful of knobs; everything else is derived)
# ----------------------------------------------------------------------------

@dataclass
class Config:
    top_n: int = 50            # size of the leaderboard we are resolving
    seed_matches: int = 3      # Phase 1: matches/item before any pruning
    soft_cap: int = 10         # Phase 2: matches/item that ends pure sampling
    ucb_c: float = 3.0         # UCB exploration factor c in mu + c*sigma; high value
                               # keeps uncertain early-losers in contention (req #1)
    prune_buffer: int = 10     # keep a safety band above the cutoff (rank top_n+buffer)
    sample_window: int = 15    # only pair rating-adjacent items (the ~50/50 matchups)
    top_bias: float = 1.0      # pull sampling toward the top of the field ("cream rises", req #2)
    explore_frac: float = 0.35 # share of matches reserved to re-examine the least-tested
                               # contender, so unlucky early losers keep getting chances (req #1)
    max_per_item: int = 18     # hard match budget per item (safety stop)
    boundary_rd: float = 70.0  # an item counts as "settled" below this sigma
    tau: float = 0.5           # Glicko-2 volatility system constant
    bt_reg: float = 1.0        # Bradley-Terry regularization (virtual games)

    @property
    def gauntlet_pool(self):
        return self.top_n + 20  # narrow to this many before entering the gauntlet


# ----------------------------------------------------------------------------
# Glicko-2 ratings
# ----------------------------------------------------------------------------

_SCALE = 173.7178
_BASE = 1500.0


@dataclass
class Rating:
    mu: float = _BASE       # latent quality
    sigma: float = 350.0    # uncertainty (RD)
    nu: float = 0.06        # volatility

    def _internal(self):
        return (self.mu - _BASE) / _SCALE, self.sigma / _SCALE


def _g(phi):
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))


def expected_score(a, b):
    """P(a beats b), shrinking toward 0.5 as either item's uncertainty grows."""
    mu_a, phi_a = a._internal()
    mu_b, phi_b = b._internal()
    phi = math.sqrt(phi_a * phi_a + phi_b * phi_b)
    return 1.0 / (1.0 + math.exp(-_g(phi) * (mu_a - mu_b)))


def update(rating, results, tau=0.5):
    """Glicko-2 update. results: list of (opponent Rating, score in {0, 0.5, 1}).

    Treating each match as a one-game rating period gives online uncertainty.
    Implements Glickman (2013) exactly; validated against his worked example.
    """
    mu, phi = rating._internal()
    sigma = rating.nu
    if not results:  # no games: uncertainty grows, rating unchanged
        return Rating(rating.mu, math.sqrt(phi * phi + sigma * sigma) * _SCALE, sigma)

    v_inv = 0.0
    delta_sum = 0.0
    for opp, s in results:
        mu_j, phi_j = opp._internal()
        gj = _g(phi_j)
        ej = 1.0 / (1.0 + math.exp(-gj * (mu - mu_j)))
        v_inv += gj * gj * ej * (1.0 - ej)
        delta_sum += gj * (s - ej)
    v = 1.0 / v_inv
    delta = v * delta_sum

    # Solve for the new volatility (Illinois algorithm on f).
    a = math.log(sigma * sigma)

    def f(x):
        ex = math.exp(x)
        num = ex * (delta * delta - phi * phi - v - ex)
        den = 2.0 * (phi * phi + v + ex) ** 2
        return num / den - (x - a) / (tau * tau)

    A = a
    if delta * delta > phi * phi + v:
        B = math.log(delta * delta - phi * phi - v)
    else:
        k = 1
        while f(a - k * tau) < 0:
            k += 1
        B = a - k * tau
    fA, fB = f(A), f(B)
    while abs(B - A) > 1e-6:
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB < 0:
            A, fA = B, fB
        else:
            fA = fA / 2.0
        B, fB = C, fC
    new_sigma = math.exp(A / 2.0)

    phi_star = math.sqrt(phi * phi + new_sigma * new_sigma)
    new_phi = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    new_mu = mu + new_phi * new_phi * delta_sum
    return Rating(new_mu * _SCALE + _BASE, new_phi * _SCALE, new_sigma)


# ----------------------------------------------------------------------------
# Bradley-Terry maximum-likelihood pass
# ----------------------------------------------------------------------------

def bradley_terry(pairs, ids, reg=1.0, tol=1e-9, max_iter=1000):
    """Global MLE re-ranking. pairs: iterable of (winner_id, loser_id).

    Regularized minorization-maximization (Hunter 2004): every item also plays
    `2*reg` virtual games (reg wins, reg losses) against a fixed average opponent
    at strength 1. That guarantees finite, identifiable estimates even when the
    comparison graph is disconnected. Returns {id: beta} (log-strength, mean 0).
    """
    ids = list(ids)
    n = len(ids)
    if n == 0:
        return {}
    idx = {i: k for k, i in enumerate(ids)}
    wins = [0.0] * n
    opp = [dict() for _ in range(n)]  # i -> {j: games between i and j}
    for w, l in pairs:
        if w not in idx or l not in idx:
            continue
        wins[idx[w]] += 1.0
        a, b = idx[w], idx[l]
        opp[a][b] = opp[a].get(b, 0) + 1
        opp[b][a] = opp[b].get(a, 0) + 1

    pi = [1.0] * n
    for _ in range(max_iter):
        change = 0.0
        new = [0.0] * n
        for i in range(n):
            denom = 2.0 * reg / (pi[i] + 1.0)  # virtual average opponent
            for j, games in opp[i].items():
                denom += games / (pi[i] + pi[j])
            new[i] = (wins[i] + reg) / denom if denom > 0 else pi[i]
        for i in range(n):
            change = max(change, abs(new[i] - pi[i]))
        pi = new
        if change < tol:
            break

    betas = {ids[i]: math.log(pi[i]) for i in range(n)}
    mean = sum(betas.values()) / n
    return {k: v - mean for k, v in betas.items()}


# ----------------------------------------------------------------------------
# Scheduler  (pure functions over engine state)
# ----------------------------------------------------------------------------

def pair_key(a, b):
    return (a, b) if a <= b else (b, a)


def determine_phase(counts, active, cfg):
    act = list(active)
    if not act:
        return 1
    if any(counts[i] < cfg.seed_matches for i in act):
        return 1
    if len(act) <= cfg.gauntlet_pool or all(counts[i] >= cfg.soft_cap for i in act):
        return 3
    return 2


def prune(ratings, counts, active, cfg):
    """Phase-2 soft pruning: bench an item only if even its optimistic estimate
    (UCB = mu + c*sigma) cannot reach the point estimate of the (top_n+buffer)-th
    item. High-uncertainty items keep a high UCB, so early bad luck never prunes
    a genuine contender -- that is the early-loss-trap defense."""
    keep_rank = cfg.top_n + cfg.prune_buffer
    if len(active) <= keep_rank:
        return set()
    ranked = sorted(active, key=lambda i: (-ratings[i].mu, i))  # id tiebreak -> deterministic
    threshold = ratings[ranked[keep_rank - 1]].mu
    safe = set(ranked[:keep_rank])
    benched = set()
    for i in active:
        if i in safe or counts[i] < cfg.seed_matches:
            continue
        if ratings[i].mu + cfg.ucb_c * ratings[i].sigma < threshold:
            benched.add(i)
    return benched


def _candidate_pairs(ranked, window):
    """Rating-adjacent pairs only -- these are the informative (~50/50) matchups.
    O(n*window) instead of O(n^2), and on-target by construction."""
    pairs = []
    n = len(ranked)
    for x in range(n):
        for y in range(x + 1, min(n, x + 1 + window)):
            pairs.append((ranked[x], ranked[y]))
    return pairs


def _best_pair(pairs, ratings, pair_counts, rng, unc_w, rep_w, rank_of=None, top_w=0.0, n=1):
    """Most informative matchup: predicted outcome closest to 50/50, nudged toward
    high uncertainty and away from repeats. top_w pulls the choice toward the top
    of the standings so the cream rises instead of the middle."""
    best, best_score = None, -1e9
    for i, j in pairs:
        p = expected_score(ratings[i], ratings[j])
        info = 1.0 - abs(2.0 * p - 1.0)                  # 1 at 50/50
        unc = ratings[i].sigma + ratings[j].sigma
        rep = pair_counts.get(pair_key(i, j), 0)
        score = info + unc_w * unc - rep_w * rep + 1e-3 * rng.random()
        if top_w and rank_of is not None:
            score += top_w * (1.0 - (rank_of[i] + rank_of[j]) / (2.0 * n))
        if score > best_score:
            best, best_score = (i, j), score
    return best


def select_match(ratings, counts, active, pair_counts, cfg, rng):
    phase = determine_phase(counts, active, cfg)
    act = sorted(active)  # deterministic base order; the seeded rng breaks ties below
    if len(act) < 2:
        return None

    if phase == 1:
        # Pure seeding: pair the least-played items, avoiding repeats.
        order = sorted(act, key=lambda i: (counts[i], rng.random()))
        a = order[0]
        rest = sorted(order[1:], key=lambda j: (counts[j], pair_counts.get(pair_key(a, j), 0), rng.random()))
        return (a, rest[0])

    # Phase 2 & 3: active sampling, ranked by UCB priority (mu + c*sigma), not mu.
    # top_bias then concentrates votes on high-priority items -- which includes
    # both the genuine cream AND uncertain dark horses (an unlucky early loser
    # keeps a high UCB via its sigma, so it gets the matches to climb back).
    # Items that are *confidently* mid (low mu, low sigma -> low UCB) fall out of
    # focus, so we stop adjudicating the settled middle.
    priority = {i: ratings[i].mu + cfg.ucb_c * ratings[i].sigma for i in act}
    ranked = sorted(act, key=lambda i: priority[i], reverse=True)

    # Exploration insurance (req #1): a fraction of matches re-examine the
    # least-tested active contender against a ~50/50 neighbor, so an unlucky
    # early loser keeps getting chances instead of starving under the top_bias.
    if rng.random() < cfg.explore_frac:
        s = min(act, key=lambda i: (counts[i], -ratings[i].sigma, rng.random()))
        pos = ranked.index(s)
        lo = max(0, pos - cfg.sample_window)
        neigh = [x for x in ranked[lo:pos + cfg.sample_window + 1] if x != s]
        if neigh:
            opp = min(neigh, key=lambda j: abs(expected_score(ratings[s], ratings[j]) - 0.5))
            return (s, opp)

    pairs = _candidate_pairs(ranked, cfg.sample_window)
    rank_of = {iid: r for r, iid in enumerate(ranked)}
    unc_w = 8e-4 if phase == 2 else 1e-3
    return _best_pair(pairs, ratings, pair_counts, rng, unc_w=unc_w, rep_w=0.5,
                      rank_of=rank_of, top_w=cfg.top_bias, n=len(ranked))


# ----------------------------------------------------------------------------
# Tournament orchestrator
# ----------------------------------------------------------------------------

class Tournament:
    def __init__(self, db, cfg=None, seed=0):
        self.db = db
        self.cfg = cfg or Config()
        self.rng = random.Random(seed)
        self.ratings = {}
        self.counts = {}
        self.active = set()
        self.pair_counts = {}
        self._load()

    def _load(self):
        ids = self.db.item_ids()
        stored = self.db.ratings()
        for iid in ids:
            r = stored.get(iid)
            if r:
                self.ratings[iid] = Rating(r["mu"], r["sigma"], r["nu"])
                self.counts[iid] = r["match_count"]
                if r["active"]:
                    self.active.add(iid)
            else:
                self.ratings[iid] = Rating()
                self.counts[iid] = 0
                self.active.add(iid)
                self._persist(iid)
        for m in self.db.matches():
            key = pair_key(m["item_a_id"], m["item_b_id"])
            self.pair_counts[key] = self.pair_counts.get(key, 0) + 1

    def _persist(self, iid):
        r = self.ratings[iid]
        self.db.set_rating(iid, r.mu, r.sigma, r.nu, self.counts[iid], iid in self.active)

    def next_match(self):
        if self.is_converged():
            return None
        return select_match(self.ratings, self.counts, self.active, self.pair_counts, self.cfg, self.rng)

    def current_phase(self):
        return determine_phase(self.counts, self.active, self.cfg)

    def record_vote(self, a, b, winner, context="Generic", margin="Tight Choice", timestamp=None):
        if winner not in (a, b):
            raise ValueError("winner must be one of the two items")
        loser = b if winner == a else a
        phase = self.current_phase()
        # update both items from their pre-update ratings
        rw, rl = self.ratings[winner], self.ratings[loser]
        self.ratings[winner] = update(rw, [(rl, 1.0)], self.cfg.tau)
        self.ratings[loser] = update(rl, [(rw, 0.0)], self.cfg.tau)
        self.counts[winner] += 1
        self.counts[loser] += 1
        self.pair_counts[pair_key(a, b)] = self.pair_counts.get(pair_key(a, b), 0) + 1
        self.db.record_match(a, b, winner, context, margin, phase, timestamp)
        self._persist(winner)
        self._persist(loser)
        if phase >= 2:
            for s in prune(self.ratings, self.counts, self.active, self.cfg):
                self.active.discard(s)
                self._persist(s)

    def is_converged(self):
        total = self.db.match_count()
        if total >= self.cfg.max_per_item * max(1, len(self.ratings)):
            return True
        if len(self.active) <= self.cfg.top_n:
            return True  # field already pruned to the band
        # Stop when the cream is settled: pool narrowed and the top band's
        # uncertainty is low. We deliberately do NOT chase a hair-split cutoff.
        if len(self.active) <= self.cfg.gauntlet_pool:
            ranked = sorted(self.active, key=lambda i: (-self.ratings[i].mu, i))
            if all(self.ratings[s].sigma < self.cfg.boundary_rd for s in ranked[:self.cfg.top_n]):
                return True
        return False

    def standings(self):
        """Online ranking by mu, descending (id tiebreak keeps it deterministic)."""
        rows = sorted(self.ratings.items(), key=lambda kv: (-kv[1].mu, kv[0]))
        return [(iid, r, self.counts[iid], iid in self.active) for iid, r in rows]

    def bradley_terry(self):
        pairs = []
        for m in self.db.matches():
            loser = m["item_b_id"] if m["winner_id"] == m["item_a_id"] else m["item_a_id"]
            pairs.append((m["winner_id"], loser))
        return bradley_terry(pairs, self.ratings.keys(), reg=self.cfg.bt_reg)

    def narrative(self):
        return compute_narrative(self.db.matches(), self.ratings, self.bradley_terry(), self.cfg)

    def stories(self, limit=None):
        names = {it["id"]: it["name"] for it in self.db.items()}
        return item_stories(self.db.matches(), self.ratings, self.bradley_terry(),
                            self.cfg, names=names, limit=limit)

    def rebuild(self):
        """Recompute all in-memory state by replaying the match history. Used
        after undo so a removed vote leaves no trace in the ratings."""
        for iid in self.ratings:
            self.ratings[iid] = Rating()
            self.counts[iid] = 0
        self.active = set(self.ratings)
        self.pair_counts = {}
        for m in self.db.matches():
            a, b, w = m["item_a_id"], m["item_b_id"], m["winner_id"]
            loser = b if w == a else a
            rw, rl = self.ratings[w], self.ratings[loser]
            self.ratings[w] = update(rw, [(rl, 1.0)], self.cfg.tau)
            self.ratings[loser] = update(rl, [(rw, 0.0)], self.cfg.tau)
            self.counts[w] += 1
            self.counts[loser] += 1
            self.pair_counts[pair_key(a, b)] = self.pair_counts.get(pair_key(a, b), 0) + 1
        for s in prune(self.ratings, self.counts, self.active, self.cfg):
            self.active.discard(s)
        for iid in self.ratings:
            self._persist(iid)

    def undo_last(self):
        m = self.db.delete_last_match()
        if m:
            self.rebuild()
        return m


# ----------------------------------------------------------------------------
# Narrative engine -- four archetypes drawn from the final scoreboard.
# ----------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def compute_narrative(matches, ratings, bt, cfg):
    ids = list(ratings.keys())
    games = {i: 0 for i in ids}
    wins = {i: 0 for i in ids}
    phase3 = {i: 0 for i in ids}
    for m in matches:
        a, b, w = m["item_a_id"], m["item_b_id"], m["winner_id"]
        games[a] += 1
        games[b] += 1
        wins[w] += 1
        if m["phase"] == 3:
            phase3[a] += 1
            phase3[b] += 1

    winrate = {i: (wins[i] / games[i]) if games[i] else 0.0 for i in ids}
    bt_rank = {iid: r + 1 for r, iid in enumerate(sorted(ids, key=lambda i: bt[i], reverse=True))}
    wr_rank = {iid: r + 1 for r, iid in enumerate(sorted(ids, key=lambda i: winrate[i], reverse=True))}

    result = {}

    # 1. Bracket Buster -- modest win-rate, but the global solver lifts it into
    #    the top tier (it lost only to eventual champions).
    busters = [i for i in ids if bt_rank[i] <= cfg.top_n and games[i] >= cfg.seed_matches
               and 0.45 <= winrate[i] <= 0.62]
    if not busters:
        busters = [i for i in ids if bt_rank[i] <= cfg.top_n and games[i] >= cfg.seed_matches]
    if busters:
        bb = max(busters, key=lambda i: wr_rank[i] - bt_rank[i])
        result["bracket_buster"] = {
            "item_id": bb, "bt_rank": bt_rank[bb], "winrate_rank": wr_rank[bb],
            "winrate": round(winrate[bb], 3), "rank_lift": wr_rank[bb] - bt_rank[bb],
        }

    # 2. Heartbreak Bubble -- the gatekeeper just below the cut (rank top_n+1),
    #    the item the sampler fought over the longest.
    ranked_bt = sorted(ids, key=lambda i: bt[i], reverse=True)
    if len(ranked_bt) > cfg.top_n:
        hb = ranked_bt[cfg.top_n]
        result["heartbreak_bubble"] = {
            "item_id": hb, "bt_rank": cfg.top_n + 1, "games": games[hb],
            "phase3_games": phase3[hb], "sigma": round(ratings[hb].sigma, 1),
        }

    # 3. Giant Slayer -- the single most surprising upset under the final model.
    best = None
    for m in matches:
        a, b, w = m["item_a_id"], m["item_b_id"], m["winner_id"]
        loser = b if w == a else a
        p = _sigmoid(bt[w] - bt[loser])
        surprise = -math.log(max(p, 1e-12))
        if best is None or surprise > best[0]:
            best = (surprise, w, loser, p, m)
    if best:
        result["giant_slayer"] = {
            "winner_id": best[1], "loser_id": best[2],
            "win_probability": round(best[3], 4), "surprise": round(best[0], 3),
            "context": best[4]["context"], "margin": best[4]["margin"],
        }

    # 4. Consensus Anchor -- lowest volatility; results track the global order
    #    almost perfectly (beats everything below, loses to everything above).
    eligible = [i for i in ids if games[i] >= 5]
    if eligible:
        def consistency(i):
            ok = tot = 0
            for m in matches:
                a, b, w = m["item_a_id"], m["item_b_id"], m["winner_id"]
                if i not in (a, b):
                    continue
                loser = b if w == a else a
                tot += 1
                if bt[w] >= bt[loser]:  # outcome agreed with the global order
                    ok += 1
            return ok / tot if tot else 0.0
        anchor = min(eligible, key=lambda i: (ratings[i].nu, -consistency(i)))
        result["consensus_anchor"] = {
            "item_id": anchor, "nu": round(ratings[anchor].nu, 5),
            "consistency": round(consistency(anchor), 3), "games": games[anchor],
        }

    return result


# ----------------------------------------------------------------------------
# Per-item story facts -- the raw material for narrating the final scoreboard.
# Each entry is structured data (record, signature wins/losses with opponent
# ranks, strength of schedule, biggest upset) plus a baseline one-line blurb.
# ----------------------------------------------------------------------------

def _blurb(tag, r, W, L, wr, sig_win, sig_loss, upset, name, cfg, faced_top20):
    sw = f"#{sig_win[0]} {name(sig_win[1])}" if sig_win else "no one"
    sl = f"#{sig_loss[0]} {name(sig_loss[1])}" if sig_loss else "no one"
    if tag == "Front-Runner":
        losses = f"its only losses to {sl}" if L else "still undefeated"
        return f"Wire-to-wire at #{r}: {W}-{L}, {losses}. The cream of the field."
    if tag == "Giant Slayer":
        return (f"Giant-killer: scalped {('#'+str(upset[0])+' '+name(upset[1]))} at a modeled "
                f"{upset[2]:.0%}. Ended up #{r} on a {W}-{L} record.")
    if tag == "Bracket Buster":
        return (f"Bracket buster: a modest {wr:.0%} record, but the solver ranks it #{r} -- it lost "
                f"almost only to top-{cfg.top_n} items and beat the rest.")
    if tag == "Iron Schedule":
        return f"Toughest draw in the field (faced {faced_top20} of the top 20). {wr:.0%} against that gauntlet earns #{r}."
    if tag == "Consensus Anchor":
        return f"The field's baseline: near-zero volatility at #{r}. Beats everyone below, loses to everyone above, like clockwork."
    if tag == "Gatekeeper":
        return f"The bubble's gatekeeper at #{r} -- fought {W+L} matches on the line to settle its place."
    if tag == "Unseen":
        return "No matches recorded yet."
    return f"#{r} on a {W}-{L} record. Beat {sw}; lost to {sl}."


def item_stories(matches, ratings, bt, cfg, names=None, limit=None):
    """Structured per-item facts ordered by Bradley-Terry rank."""
    name = (lambda s: (names or {}).get(s, s))
    ids = list(ratings.keys())
    n = len(ids)
    if not ids:
        return []
    bt_order = sorted(ids, key=lambda i: bt[i], reverse=True)
    bt_rank = {s: i + 1 for i, s in enumerate(bt_order)}

    won = {i: [] for i in ids}
    lost = {i: [] for i in ids}
    for m in matches:
        a, b, w = m["item_a_id"], m["item_b_id"], m["winner_id"]
        loser = b if w == a else a
        won[w].append(loser)
        lost[loser].append(w)
    games = {i: len(won[i]) + len(lost[i]) for i in ids}
    winrate = {i: (len(won[i]) / games[i] if games[i] else 0.0) for i in ids}
    wr_rank = {s: i + 1 for i, s in enumerate(sorted(ids, key=lambda i: winrate[i], reverse=True))}
    sos = {i: (sum(bt[o] for o in won[i] + lost[i]) / games[i] if games[i] else -9.0) for i in ids}
    sos_rank = {s: i + 1 for i, s in enumerate(sorted(ids, key=lambda i: sos[i], reverse=True))}
    nu_order = sorted([i for i in ids if games[i] >= 5], key=lambda i: ratings[i].nu)
    nu_rank = {s: i + 1 for i, s in enumerate(nu_order)}

    def prob(i, j):
        return 1.0 / (1.0 + math.exp(-(bt[i] - bt[j])))

    def labeled(opps, k=6):  # [(rank, id)] strongest first
        return [(bt_rank[o], o) for o in sorted(set(opps), key=lambda o: bt_rank[o])][:k]

    order = bt_order[:limit] if limit else bt_order
    stories = []
    for s in order:
        r, W, L, g = bt_rank[s], len(won[s]), len(lost[s]), games[s]
        beat = labeled(won[s])
        lost_to = labeled(lost[s])
        sig_win = beat[0] if beat else None
        sig_loss = lost_to[0] if lost_to else None
        upset = None
        if won[s]:
            o = min(won[s], key=lambda o: prob(s, o))
            upset = (bt_rank[o], o, round(prob(s, o), 3))
        worst_loss_rank = max((bt_rank[o] for o in lost[s]), default=0)
        lost_only_top = bool(lost[s]) and worst_loss_rank <= cfg.top_n
        faced_top20 = sum(1 for o in won[s] + lost[s] if bt_rank[o] <= 20)
        lift = wr_rank[s] - r

        tag = "Steady"
        if g == 0:
            tag = "Unseen"
        elif r <= 3:
            tag = "Front-Runner"
        elif upset and upset[0] <= r - 15 and upset[2] < 0.25:
            tag = "Giant Slayer"
        elif r <= cfg.top_n and lift >= 10 and lost_only_top:
            tag = "Bracket Buster"
        elif sos_rank[s] <= max(5, n // 7) and g >= 5:
            tag = "Iron Schedule"
        elif s in nu_rank and nu_rank[s] <= max(3, len(nu_order) // 10):
            tag = "Consensus Anchor"
        elif abs(r - cfg.top_n) <= 4 and g >= 8:
            tag = "Gatekeeper"

        stories.append({
            "rank": r, "item_id": s, "name": name(s), "record": f"{W}-{L}",
            "winrate": round(winrate[s], 3), "games": g, "mu": round(ratings[s].mu),
            "sigma": round(ratings[s].sigma, 1), "nu": round(ratings[s].nu, 5),
            "sos_rank": sos_rank[s], "tag": tag,
            "beat": [(rk, name(o)) for rk, o in beat],
            "lost_to": [(rk, name(o)) for rk, o in lost_to],
            "biggest_upset": (upset[0], name(upset[1]), upset[2]) if upset else None,
            "blurb": _blurb(tag, r, W, L, winrate[s], sig_win, sig_loss, upset, name, cfg, faced_top20),
        })
    return stories
