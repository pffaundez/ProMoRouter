"""Shared nested support sets and per-query metrics for the RQ3 curves."""
from collections import Counter
import random

BUDGETS = (0, 2, 4, 6, 8)
SUBSET_SEED = 20261130


def support_orders(qids):
    order = sorted(set(qids))
    if len(order) != BUDGETS[-1]:
        raise ValueError("RQ3 requires eight distinct support queries")
    random.Random(SUBSET_SEED).shuffle(order)
    # Every query appears exactly k times among the eight subsets at budget k.
    return [order[i:] + order[:i] for i in range(len(order))]


def curve_scores(orders, zero, eight, score_subset):
    output = {0: [((), zero)], 8: [(tuple(sorted(orders[0])), eight)]}
    for k in BUDGETS[1:-1]:
        output[k] = [(tuple(order[:k]), score_subset(set(order[:k]))) for order in orders]
    return output


def summarize_curve(scores_by_k, truth, pool, held, lam):
    baseline = scores_by_k[0][0][1].flatten(1).argmax(1)
    n = len(baseline)
    reward = truth[..., 0] - lam * truth[..., 1]
    held_indices = {pool.index(model) for model in held}
    points = {}
    for k, runs in sorted(scores_by_k.items()):
        points[str(k)] = []
        for qids, scores in runs:
            if not scores.isfinite().all():
                raise ValueError(f"Nonfinite scores at k={k}")
            selected = scores.flatten(1).argmax(1)
            values = truth.flatten(1, 2).gather(
                1, selected[:, None, None].expand(-1, 1, truth.shape[-1])
            ).squeeze(1)
            p, c = values[:, :2].double().mean(0).tolist()
            ids = selected.tolist()
            per_query_r = reward.flatten(1).gather(1, selected[:, None]).squeeze(1)
            points[str(k)].append(dict(
                support_qids=sorted(qids), P=p, C=c, R=p-lam*c,
                changed_fraction=float((selected != baseline).sum())/n,
                top_pair_share=max(Counter(ids).values())/n,
                held_out_share=sum(i % len(pool) in held_indices for i in ids)/n,
                selected_action_ids=ids, reward_by_query=per_query_r.tolist(),
            ))
    return points
