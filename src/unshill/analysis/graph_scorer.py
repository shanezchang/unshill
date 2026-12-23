"""Principled graph-theoretic and temporal provenance primitives (zero-GPU, pure Python).

Implements:
1. Normalized Jensen-Shannon Divergence for temporal subreddit regime-shift detection
   (exposing aged/hijacked accounts that abruptly pivot from hobby subs to brand drops).
2. FRAUDAR-inspired column-weighted greedy bipartite peeling (Hooi et al., KDD 2016)
   over the log-lift weighted Author x Entity bipartite graph in O(|E| log |V|).
3. Smooth dimensionless log-odds risk aggregation over normalized structural features.
"""

from __future__ import annotations

import collections
import heapq
import math
from typing import Any


def compute_js_divergence(
    dist_p: dict[str, float],
    dist_q: dict[str, float],
) -> float:
    """Compute base-2 normalized Jensen-Shannon divergence in [0.0, 1.0]."""
    if not dist_p or not dist_q:
        return 0.0
    total_p = sum(dist_p.values())
    total_q = sum(dist_q.values())
    if total_p <= 0 or total_q <= 0:
        return 0.0

    keys = set(dist_p) | set(dist_q)
    js = 0.0
    for k in keys:
        p = dist_p.get(k, 0.0) / total_p
        q = dist_q.get(k, 0.0) / total_q
        m = 0.5 * (p + q)
        if p > 0.0 and m > 0.0:
            js += 0.5 * p * math.log2(p / m)
        if q > 0.0 and m > 0.0:
            js += 0.5 * q * math.log2(q / m)
    return round(max(0.0, min(1.0, js)), 4)


def compute_temporal_regime_shift(
    dated_items: list[tuple[float, str, set[str]]],
    promo_subreddits: frozenset[str],
) -> tuple[float, bool]:
    """Detect abrupt hobby-to-commercial pivots across an author's chronological timeline.

    Each tuple in ``dated_items`` is ``(created_utc, subreddit_lower, entities_set)``.
    Returns ``(js_divergence, is_hijack_pivot)`` where ``is_hijack_pivot`` is True when
    a long-horizon non-promo historical baseline abruptly pivots into a promo subreddit
    while introducing a brand/domain never seen in the historical window.
    """
    valid = sorted((x for x in dated_items if x[0] > 0), key=lambda x: x[0])
    if len(valid) < 4:
        return 0.0, False

    span_days = (valid[-1][0] - valid[0][0]) / 86400.0
    if span_days < 30.0:
        return 0.0, False

    split_idx = max(2, int(len(valid) * 0.75))
    hist = valid[:split_idx]
    recent = valid[split_idx:]
    if not recent:
        return 0.0, False

    hist_subs: dict[str, float] = collections.Counter(s for _, s, _ in hist)
    rec_subs: dict[str, float] = collections.Counter(s for _, s, _ in recent)
    js = compute_js_divergence(hist_subs, rec_subs)

    hist_promo_ratio = sum(1 for _, s, _ in hist if s in promo_subreddits) / len(hist)
    rec_promo_ratio = sum(1 for _, s, _ in recent if s in promo_subreddits) / len(recent)

    hist_entities: set[str] = set()
    for _, _, ents in hist:
        hist_entities.update(ents)

    rec_new_entities: set[str] = set()
    for _, s, ents in recent:
        if s in promo_subreddits:
            rec_new_entities.update(ents - hist_entities)

    # True hijack/aged-account pivot: strictly non-promo organic history (<= 15% promo)
    # suddenly jumping to >= 80% promo in the recent tail with JS >= 0.85 and unseen brand drop.
    is_pivot = (
        hist_promo_ratio <= 0.15
        and rec_promo_ratio >= 0.80
        and js >= 0.85
        and bool(rec_new_entities)
    )
    return js, is_pivot


def fraudar_bipartite_peeling(
    user_entity_weights: dict[str, dict[str, float]],
) -> tuple[set[str], set[str], dict[str, float]]:
    """Column-weighted greedy bipartite peeling inspired by FRAUDAR (Hooi et al., KDD 2016).

    Given positive log-lift weights ``w[u][e]`` connecting users ``U`` and commercial entities ``E``,
    greedily peels the lowest-weighted-degree node from either side in O(|E| log |V|) to find the
    densest suspicious bipartite core ``(U*, E*)`` maximizing average edge weight ``sum(W) / (|U| + |E|)``.

    Returns:
      - ``best_users``: suspicious user core ``U*``
      - ``best_entities``: suspicious entity core ``E*``
      - ``user_scores``: normalized continuous suspicion score in ``[0.0, 1.0]`` per user
    """
    users = {u for u, ents in user_entity_weights.items() if ents}
    if not users:
        return set(), set(), {}

    # Build adjacency maps and column-inverse weights (FRAUDAR Theorem 1 damping on high-degree columns)
    u_adj: dict[str, dict[str, float]] = {}
    e_adj: dict[str, dict[str, float]] = collections.defaultdict(dict)
    e_deg: collections.Counter[str] = collections.Counter()

    for u, ents in user_entity_weights.items():
        for e, w in ents.items():
            if w > 0:
                e_deg[e] += 1

    total_weight = 0.0
    for u, ents in user_entity_weights.items():
        row: dict[str, float] = {}
        for e, raw_w in ents.items():
            if raw_w <= 0:
                continue
            # Inverse log column-degree damping prevents popular organic hubs from dominating density
            col_w = raw_w / math.log2(2.0 + e_deg[e])
            row[e] = col_w
            e_adj[e][u] = col_w
            total_weight += col_w
        if row:
            u_adj[u] = row

    active_u = set(u_adj.keys())
    active_e = set(e_adj.keys())
    if not active_u or not active_e:
        return set(), set(), {}

    u_wdeg = {u: sum(row.values()) for u, row in u_adj.items()}
    e_wdeg = {e: sum(row.values()) for e, row in e_adj.items()}

    # Baseline normalized score for every user from weighted degree before peeling
    max_u_deg = max(u_wdeg.values()) if u_wdeg else 1.0
    base_scores = {u: min(1.0, u_wdeg[u] / max(1e-9, max_u_deg)) for u in active_u}

    heap: list[tuple[float, str, str]] = []
    for u, deg in sorted(u_wdeg.items()):
        heapq.heappush(heap, (deg, "u", u))
    for e, deg in sorted(e_wdeg.items()):
        heapq.heappush(heap, (deg, "e", e))

    best_density = total_weight / max(1, len(active_u) + len(active_e))
    peel_order: list[tuple[str, str]] = []
    best_step = 0
    step = 0

    while active_u and active_e and heap:
        deg, kind, node = heapq.heappop(heap)
        if kind == "u":
            if node not in active_u or abs(deg - u_wdeg[node]) > 1e-9:
                continue
            active_u.remove(node)
            peel_order.append(("u", node))
            for e, w in sorted(u_adj[node].items()):
                if e in active_e:
                    total_weight -= w
                    e_wdeg[e] = max(0.0, e_wdeg[e] - w)
                    heapq.heappush(heap, (e_wdeg[e], "e", e))
        else:
            if node not in active_e or abs(deg - e_wdeg[node]) > 1e-9:
                continue
            active_e.remove(node)
            peel_order.append(("e", node))
            for u, w in sorted(e_adj[node].items()):
                if u in active_u:
                    total_weight -= w
                    u_wdeg[u] = max(0.0, u_wdeg[u] - w)
                    heapq.heappush(heap, (u_wdeg[u], "u", u))

        step += 1
        denom = len(active_u) + len(active_e)
        if denom > 0 and active_u and active_e:
            density = max(0.0, total_weight) / denom
            if density > best_density:
                best_density = density
                best_step = step

    # Reconstruct best dense core (U*, E*)
    best_u = set(u_adj.keys())
    best_e = set(e_adj.keys())
    for kind, node in peel_order[:best_step]:
        if kind == "u":
            best_u.discard(node)
        else:
            best_e.discard(node)

    # Combine peel survivability (core membership) with damped weighted degree
    user_scores: dict[str, float] = {}
    for u in u_adj:
        in_core = 1.0 if (u in best_u and best_density >= 0.45 and len(best_u) >= 2) else 0.0
        score = 0.55 * in_core + 0.45 * base_scores[u]
        user_scores[u] = round(max(0.0, min(1.0, score)), 4)

    return best_u, best_e, user_scores


def fit_bipartite_reference(
    user_entity_weights: dict[str, dict[str, float]],
) -> tuple[dict[str, int], set[str], float, dict[str, float]]:
    """Fit frozen training-graph statistics for leak-free inductive bipartite scoring.

    Returns ``(entity_degrees, core_entities, max_u_deg, train_user_scores)`` computed strictly
    over the training/reference bipartite graph so unseen authors can be scored inductively
    without transductive CV leakage or online batch-size scaling shift.
    """
    users = {u for u, ents in user_entity_weights.items() if ents}
    if not users:
        return {}, set(), 1.0, {}

    e_deg: collections.Counter[str] = collections.Counter()
    for ents in user_entity_weights.values():
        for e, w in ents.items():
            if w > 0:
                e_deg[e] += 1

    u_wdeg: dict[str, float] = {}
    for u, ents in user_entity_weights.items():
        s = sum(raw_w / math.log2(2.0 + e_deg[e]) for e, raw_w in ents.items() if raw_w > 0)
        if s > 0:
            u_wdeg[u] = s
    max_u_deg = max(u_wdeg.values()) if u_wdeg else 1.0

    best_u, best_e, train_scores = fraudar_bipartite_peeling(user_entity_weights)
    # Only retain core entities when the peeled core satisfied FRAUDAR's density gate
    core_entities = set(best_e) if (len(best_u) >= 2 and any(train_scores.get(u, 0.0) >= 0.55 for u in best_u)) else set()
    return dict(e_deg), core_entities, max_u_deg, train_scores


def score_inductive_bipartite_author(
    u_edges: dict[str, float],
    entity_degrees: dict[str, int],
    core_entities: set[str] | frozenset[str],
    max_u_deg: float,
) -> float:
    """Inductively score one author against frozen training-graph statistics.

    Uses the identical degree-damping formula ``deg_eff(e) = max(1, deg_ref(e))`` and core-entity
    intersection ``I[edges(u) & E* != empty]`` for both training-fold and held-out test authors,
    eliminating train/test covariate shift in ``z_bip``.
    """
    if not u_edges:
        return 0.0
    u_wdeg = 0.0
    for e, raw_w in u_edges.items():
        if raw_w <= 0:
            continue
        deg_e = max(1, entity_degrees.get(e, 0))
        u_wdeg += raw_w / math.log2(2.0 + deg_e)
    base_score = min(1.0, u_wdeg / max(1e-9, max_u_deg))
    in_core = 1.0 if (core_entities and (set(u_edges) & core_entities)) else 0.0
    return round(max(0.0, min(1.0, 0.55 * in_core + 0.45 * base_score)), 4)


def compute_log_odds_trust(features: dict[str, float]) -> tuple[int, float]:
    """Principled smooth logistic scoring over dimensionless normalized features in [0, 1].

    Avoids discontinuous ad-hoc point jumps while emitting calibrated risk probabilities
    ``p_risk = sigmoid(eta)`` and interpretable authenticity scores ``round(100 * (1 - p_risk))``.
    """
    # Calibrated unit-scale log-odds coefficients (prior log-odds beta_0 = -2.8 => ~5.7% base risk)
    eta = (
        -2.80
        + 4.40 * features.get("z_self_claim", 0.0)
        + 2.65 * features.get("z_domain_conc", 0.0)
        + 2.45 * features.get("z_brand_lift", 0.0)
        + 2.60 * features.get("z_template_dup", 0.0)
        + 2.55 * features.get("z_temporal_shift", 0.0)
        + 1.95 * features.get("z_broadcast_burst", 0.0)
        + 1.75 * features.get("z_title_dup", 0.0)
        + 1.35 * features.get("z_mod_removed", 0.0)
        + 0.75 * features.get("z_promo_iso", 0.0)
        + 0.65 * features.get("z_bipartite", 0.0)
        - 1.65 * features.get("z_fan_guard", 0.0)
    )
    eta = max(-20.0, min(20.0, eta))
    p_risk = 1.0 / (1.0 + math.exp(-eta))
    trust_score = max(0, min(100, round(100.0 * (1.0 - p_risk))))
    return trust_score, round(p_risk, 4)


def feature_dict_to_vector(features: dict[str, Any]) -> list[float]:
    """Deterministic ordered feature vector for supervised ML baselines (LR / GBDT)."""
    ordered_keys = (
        "z_self_claim",
        "z_domain_conc",
        "z_brand_lift",
        "z_template_dup",
        "z_temporal_shift",
        "z_broadcast_burst",
        "z_title_dup",
        "z_mod_removed",
        "z_promo_iso",
        "z_bipartite",
        "z_fan_guard",
    )
    return [float(features.get(k, 0.0)) for k in ordered_keys]
