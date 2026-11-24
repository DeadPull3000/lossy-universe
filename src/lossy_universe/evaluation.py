from collections import defaultdict

import numpy as np
from scipy.stats import hypergeom, spearmanr

from .data import FAMILIAR
from .detection import normalise, rank


# The scorer accumulates squared distances in float64. The tolerance allows
# roundoff when a near-zero squared distance is converted back to a distance.
DISTANCE_BOUND_ATOL = 1e-6


def check_embedding_bound(original, reconstructed, original_scores, reconstructed_scores, ids):
    """Check the kth-distance bound for paired inputs to a fixed reference bank."""
    movement = np.linalg.norm(normalise(reconstructed) - normalise(original), axis=1)
    score_shift = np.abs(np.asarray(reconstructed_scores, dtype=np.float64) - original_scores)
    excess = score_shift - movement
    failures = np.flatnonzero(excess > DISTANCE_BOUND_ATOL)
    if len(failures):
        index = failures[0]
        raise ValueError(
            f"kNN score shift exceeds embedding movement for {ids[index]} "
            f"({score_shift[index]:.8g} vs {movement[index]:.8g}, atol={DISTANCE_BOUND_ATOL:g})"
        )
    return {
        "checked_count": len(ids),
        "max_embedding_movement": float(movement.max()),
        "max_score_shift": float(score_shift.max()),
        "max_bound_excess": max(0., float(excess.max())),
        "absolute_tolerance": DISTANCE_BOUND_ATOL,
    }


def replay_primary_contrast(members, scores, summary, config, condition):
    pool = f"p{config.primary_percentage:02d}"
    k = config.primary_budget
    ids = [row["object_id"] for row in members]
    hidden = {row["object_id"] for row in members if row["class_id"] in (0, 1)}
    if not hidden or not 0 < k <= len(ids):
        raise ValueError("Invalid primary pool or review budget")
    reported = {(row["seed"], row["condition"]): row for row in summary["primary"]
                if row["pool"] == pool and row["method"] == "knn" and row["k"] == k}

    counts = []
    for seed in config.seeds:
        hits = {}
        for variant in ("original", condition):
            values = scores[seed, variant]
            queue = rank([values[key]["knn"] for key in ids], ids)[:k]
            hits[variant] = sum(ids[index] in hidden for index in queue)
            recorded = reported.get((seed, variant))
            if recorded is None or (recorded["hidden"], recorded["hidden_hits"], recorded["recall"]) != (
                len(hidden), hits[variant], hits[variant] / len(hidden)
            ):
                raise ValueError(f"Primary recall differs from the report for seed {seed}, {variant}")
        counts.append({"seed": seed, "original_hits": hits["original"], "encoded_hits": hits[condition]})

    delta = sum(row["original_hits"] - row["encoded_hits"] for row in counts)
    loss = delta / (len(counts) * len(hidden))
    expected = summary["pool_results"][pool]["contrasts"][condition]["loss"]
    if not np.isclose(loss, expected, atol=1e-12, rtol=0):
        raise ValueError(f"Primary recall loss differs from the report for {condition}")
    return {"pool": pool, "k": k, "condition": condition, "hidden": len(hidden), "loss": loss, "counts": counts}


def queue_counts(order, labels, k):
    if not 0 < k <= len(order) or len(order) != len(labels):
        raise ValueError("Invalid review budget or queue shape")
    labels = np.asarray(labels)
    hits = np.bincount(labels[order[:k]], minlength=10)[:2]
    totals = np.bincount(labels, minlength=10)[:2]
    return hits, totals


def random_reference(n, m, k):
    if not 0 < m <= n or not 0 < k <= n:
        raise ValueError("Invalid random review denominators")
    lower, upper = hypergeom.ppf([0.025, 0.975], n, m, k).astype(int)
    return {"expected_hits": k * m / n, "expected_recall": k / n, "expected_precision": m / n,
            "lower_hits": int(lower), "upper_hits": int(upper), "recall_ceiling": min(k, m) / m}


def _macro_f1(confusion):
    denominator = confusion.sum(axis=-2) + confusion.sum(axis=-1)
    diagonal = np.diagonal(confusion, axis1=-2, axis2=-1)
    return np.divide(2 * diagonal, denominator, out=np.zeros_like(denominator, dtype=float),
                     where=denominator != 0).mean(axis=-1)


def occurrence_hits(order, multiplicities, hidden, k):
    counts = multiplicities[..., order]
    prior = np.cumsum(counts, axis=-1) - counts
    taken = np.minimum(counts, np.maximum(k - prior, 0))
    return taken @ hidden[order].astype(np.int64)


def _percentiles(values):
    return [float(value) for value in np.quantile(values, (0.025, 0.975), method="linear")]


def paired_intervals(labels, ordered, predictions, conditions, k, draws, seed):
    labels = np.asarray(labels)
    strata = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    hidden = labels < 2
    known = ~hidden
    n, m = len(labels), int(hidden.sum())
    rng = np.random.default_rng(seed)
    multiplicities = np.empty((draws, n), dtype=np.int32)
    for stratum in strata:
        counts = rng.multinomial(len(stratum), np.full(len(stratum), 1 / len(stratum)), size=draws)
        multiplicities[:, stratum] = counts

    recall, f1 = {}, {}
    for key, order in ordered.items():
        recall[key] = occurrence_hits(order, multiplicities, hidden, k) / m
        codes = (labels - 2) * 8 + predictions[key] - 2
        confusion = np.zeros((draws, 64), dtype=np.int32)
        for code in np.unique(codes[known]):
            confusion[:, code] = multiplicities[:, known & (codes == code)].sum(axis=1)
        f1[key] = _macro_f1(confusion.reshape(draws, 8, 8))
    seeds = sorted({seed for seed, _ in ordered})
    out = {}
    for condition in conditions:
        loss = np.mean([recall[s, "original"] - recall[s, condition] for s in seeds], axis=0)
        f1_loss = np.mean([f1[s, "original"] - f1[s, condition] for s in seeds], axis=0)
        out[condition] = {"loss_ci": _percentiles(loss), "h2_ci": _percentiles(np.abs(loss) - np.abs(f1_loss))}
    return out


def evaluate(pools, scores, encodings, thresholds, config):
    metric_rows, rank_rows, pool_results, diagnostics = [], [], {}, []
    seeds = sorted(thresholds)
    conditions = tuple(encodings)
    for pool_id, members in pools.items():
        ids = [row["object_id"] for row in members]
        labels = np.array([row["class_id"] for row in members])
        known = labels >= 2
        payload_sizes = {condition: sum(encodings[condition][key]["bytes"] for key in ids) for condition in conditions}
        orders, predictions, recalls, macro_f1s = {}, {}, {}, {}
        for seed in seeds:
            original = [scores[seed, "original"][key] for key in ids]
            for condition in conditions:
                rows = [scores[seed, condition][key] for key in ids]
                predicted = np.array([row["prediction"] for row in rows])
                predictions[seed, condition] = predicted
                confusion = np.bincount((labels[known] - 2) * 8 + predicted[known] - 2, minlength=64).reshape(8, 8)
                macro_f1 = float(_macro_f1(confusion))
                macro_f1s[seed, condition] = macro_f1
                for method in ("knn", "msp"):
                    values = np.array([row[method] for row in rows])
                    baseline = np.array([row[method] for row in original])
                    order, base_order = rank(values, ids), rank(baseline, ids)
                    ranks, base_ranks = np.argsort(order) + 1, np.argsort(base_order) + 1
                    alarms = values > thresholds[seed][method]["threshold"]
                    rank_rows.extend({
                        "pool": pool_id, "seed": seed, "condition": condition, "method": method,
                        "object_id": key, "class_id": int(labels[i]), "rank": int(ranks[i]),
                        "original_rank": int(base_ranks[i]), "score": float(values[i]),
                        "original_score": float(baseline[i]), "alarm": bool(alarms[i]),
                    } for i, key in enumerate(ids))
                    if method == "knn":
                        orders[seed, condition] = order
                    if condition.startswith("jpeg"):
                        shift = values - baseline
                        k = config.primary_budget
                        gap = float(baseline[base_order[k - 1]] - baseline[base_order[k]]) if k < len(ids) else None
                        distortion = np.array([encodings[condition][key]["mse"] for key in ids])
                        for group, mask in (("familiar", known), ("disturbed", labels == 0), ("merging", labels == 1)):
                            x, y = distortion[mask], np.abs(shift[mask])
                            rho = float(spearmanr(x, y).statistic) if len(x) >= 3 and np.ptp(x) and np.ptp(y) else None
                            diagnostics.append({
                                "pool": pool_id, "seed": seed, "condition": condition, "method": method,
                                "group": group, "count": len(x), "distortion_score_spearman": rho,
                                "cutoff_gap": gap, "max_score_shift": float(np.abs(shift).max()),
                                "cutoff_ties": int(np.count_nonzero(baseline == baseline[base_order[k - 1]])),
                            })
                    for k in config.budgets:
                        hits, totals = queue_counts(order, labels, k)
                        hidden_hits, hidden_count = int(hits.sum()), int(totals.sum())
                        top, prior = set(order[:k]), set(base_order[:k])
                        chance = random_reference(len(ids), hidden_count, k)
                        metric_rows.append({
                            "pool": pool_id, "seed": seed, "condition": condition, "method": method, "k": k,
                            "n": len(ids), "hidden": hidden_count, "hidden_hits": hidden_hits,
                            "disturbed_hits": int(hits[0]), "merging_hits": int(hits[1]),
                            "disturbed_count": int(totals[0]), "merging_count": int(totals[1]),
                            "recall": hidden_hits / hidden_count, "precision": hidden_hits / k,
                            "disturbed_recall": float(hits[0] / totals[0]) if totals[0] else None,
                            "merging_recall": float(hits[1] / totals[1]) if totals[1] else None,
                            "familiar_false_alarms": int(alarms[known].sum()),
                            "familiar_count": int(known.sum()), "familiar_false_positive_rate": float(alarms[known].mean()),
                            "withheld_alarms": int(alarms[~known].sum()), "withheld_true_positive_rate": float(alarms[~known].mean()),
                            "overlap": len(top & prior), "familiar_promoted": sum(bool(known[i]) for i in top - prior),
                            "withheld_retained": sum(not known[i] for i in top & prior),
                            "withheld_lost": sum(not known[i] for i in prior - top),
                            "withheld_gained": sum(not known[i] for i in top - prior),
                            "macro_f1": macro_f1, "per_class_recall": (
                                np.diag(confusion) / confusion.sum(axis=1)).tolist(),
                            "payload_bytes": payload_sizes[condition],
                            "bits_per_pixel": 8 * payload_sizes[condition] / (config.size * config.size * len(ids)),
                            "savings_vs_png": 1 - payload_sizes[condition] / payload_sizes["png"],
                            "savings_vs_raw": 1 - payload_sizes[condition] / payload_sizes["original"],
                            "chance": chance,
                        })
                        if method == "knn" and k == config.primary_budget:
                            recalls[seed, condition] = hidden_hits / hidden_count
        jpeg = [condition for condition in conditions if condition.startswith("jpeg")]
        intervals = paired_intervals(labels, orders, predictions, jpeg, config.primary_budget,
                                     config.bootstrap_draws, config.bootstrap_seed)
        contrasts = {}
        for condition in jpeg:
            change = [recalls[s, "original"] - recalls[s, condition] for s in seeds]
            f1_change = [macro_f1s[s, "original"] - macro_f1s[s, condition] for s in seeds]
            loss = float(np.mean(change))
            low, high = intervals[condition]["loss_ci"]
            contrasts[condition] = {
                "loss": loss, "seed_losses": change, "seed_f1_changes": f1_change,
                "h2": abs(loss) - abs(float(np.mean(f1_change))),
                "five_point_status": "within" if high < 0.05 else "exceeds" if low > 0.05 else "unresolved",
            } | intervals[condition]
        baseline_rows = [row for row in metric_rows if row["pool"] == pool_id and row["condition"] == "original"
                         and row["method"] == "knn" and row["k"] == config.primary_budget]
        weak = [row["seed"] for row in baseline_rows if row["hidden_hits"] <= row["chance"]["upper_hits"]]
        pool_results[pool_id] = {
            "n": len(ids), "hidden": int((~known).sum()), "contrasts": contrasts,
            "weak_original_seeds": weak, "original_above_chance_majority": len(seeds) - len(weak) > len(seeds) / 2,
        }
    return metric_rows, rank_rows, diagnostics, pool_results
