"""Forgetting metric.

Notation:
    a[t][i] = performance (mAP) on domain i, measured after training through domain t.
Forgetting at the END (after last domain T):
    F = mean_i max_{t<=T} a[t][i] - a[T][i]   (smaller is better)
"""
from __future__ import annotations

from typing import Dict, List


def compute_forgetting(acc_matrix: Dict[int, Dict[str, float]],
                       domain_order: List[str]) -> float:
    """
    Args:
        acc_matrix: {t: {domain_name: mAP}}, recorded after training domain t.
        domain_order: list of domain keys in training order.
    """
    if not acc_matrix:
        return 0.0
    T = max(acc_matrix.keys())
    forget = []
    # only domains that were seen before the last step can "forget"
    for i, d in enumerate(domain_order[:-1]):
        # Missing/skipped evaluations are not zero-accuracy observations.
        if d not in acc_matrix[T]:
            continue
        values = [acc_matrix[t][d] for t in acc_matrix if t >= i and d in acc_matrix[t]]
        if not values:
            continue
        best = max(values)
        last = acc_matrix[T][d]
        forget.append(best - last)
    if not forget:
        return 0.0
    return sum(forget) / len(forget)
