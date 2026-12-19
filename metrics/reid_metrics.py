"""Standard ReID evaluation: mAP and CMC@k.

Protocol (Market-1501 / common LReID):
    For each query q:
        - remove gallery items with the same pid AND same camid as q.
        - rank remaining gallery by similarity.
        - compute AP, and update CMC.
    mAP  = mean over queries.
    CMC  = cumulative match characteristic at rank 1, 5, 10, ...
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple
import warnings

import numpy as np
import torch
from tqdm import tqdm

from .rerank import re_ranking


def _pad_cmc(cmc: np.ndarray, max_rank: int) -> np.ndarray:
    if len(cmc) >= max_rank:
        return cmc[:max_rank]
    if len(cmc) == 0:
        return np.zeros(max_rank, dtype=np.float32)
    return np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")


@torch.no_grad()
def compute_distance_matrix(
    qf: torch.Tensor,
    gf: torch.Tensor,
    metric: str = "cosine",
    feat_norm: bool = True,
) -> torch.Tensor:
    """qf: (Nq, D), gf: (Ng, D) → (Nq, Ng). Smaller = more similar."""
    if feat_norm or metric == "cosine":
        qf = torch.nn.functional.normalize(qf, dim=1)
        gf = torch.nn.functional.normalize(gf, dim=1)
    if metric == "cosine":
        return 1.0 - qf @ gf.t()
    elif metric == "euclidean":
        m, n = qf.size(0), gf.size(0)
        distmat = (qf ** 2).sum(1, keepdim=True).expand(m, n) + \
                  (gf ** 2).sum(1, keepdim=True).expand(n, m).t()
        distmat.addmm_(qf, gf.t(), beta=1, alpha=-2)
        return distmat.clamp(min=1e-12).sqrt()
    else:
        raise ValueError(metric)


def evaluate_rank(
    distmat: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    q_camids: np.ndarray,
    g_camids: np.ndarray,
    max_rank: int = 50,
    use_metric_cuhk03: bool = False,
    show_progress: bool = False,
    progress_desc: str = "evaluate rank",
) -> Tuple[np.ndarray, float]:
    """Market-1501-style mAP and CMC.

    Returns:
        cmc (max_rank,): CMC curve.
        mAP (float).
    """
    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g

    indices = np.argsort(distmat, axis=1).astype(np.int32, copy=False)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc, all_AP = [], []
    num_valid_q = 0
    query_iter = range(num_q)
    if show_progress:
        query_iter = tqdm(query_iter, desc=progress_desc, leave=False)

    ranks = np.arange(1, num_g + 1, dtype=np.float32)
    for q_idx in query_iter:
        q_pid, q_camid = q_pids[q_idx], q_camids[q_idx]
        order = indices[q_idx]
        # remove same (pid, camid) gallery items
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = ~remove
        raw_cmc = matches[q_idx][keep]

        if not np.any(raw_cmc):
            continue  # this query has no ground-truth in gallery

        if use_metric_cuhk03:
            kept_g_pids = g_pids[order][keep]
            pid_to_indices = defaultdict(list)
            for idx, pid in enumerate(kept_g_pids):
                pid_to_indices[pid].append(idx)
            cmc = np.zeros(max_rank, dtype=np.float32)
            repeats = 10
            for _ in range(repeats):
                mask = np.zeros(len(raw_cmc), dtype=bool)
                for indices_per_pid in pid_to_indices.values():
                    mask[np.random.choice(indices_per_pid)] = True
                sampled_cmc = raw_cmc[mask].cumsum()
                sampled_cmc[sampled_cmc > 1] = 1
                cmc += _pad_cmc(sampled_cmc.astype(np.float32), max_rank)
            cmc /= repeats
        else:
            cmc = raw_cmc.cumsum()
            cmc[cmc > 1] = 1
            cmc = _pad_cmc(cmc.astype(np.float32), max_rank)

        all_cmc.append(cmc)
        num_valid_q += 1

        # AP
        num_rel = raw_cmc.sum()
        tmp_cmc = raw_cmc.cumsum()
        precision = tmp_cmc / ranks[: len(tmp_cmc)]
        AP = (precision * raw_cmc).sum() / num_rel
        all_AP.append(AP)

    if num_valid_q == 0:
        warnings.warn(
            "No valid query found during ReID evaluation. This usually means "
            "query/gallery split or camid parsing is invalid for this dataset.",
            RuntimeWarning,
        )
        return np.zeros(max_rank), 0.0

    all_cmc = np.stack(all_cmc).astype(np.float32).mean(axis=0)
    mAP = float(np.mean(all_AP))
    return all_cmc, mAP


@torch.no_grad()
def compute_mAP_CMC(
    qf: torch.Tensor,
    gf: torch.Tensor,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    q_camids: np.ndarray,
    g_camids: np.ndarray,
    metric: str = "cosine",
    max_rank: int = 50,
    rerank: bool = False,
    use_metric_cuhk03: bool = False,
    feat_norm: bool = True,
    show_progress: bool = False,
    progress_desc: str = "evaluate rank",
) -> Dict[str, float]:
    q_g_dist = compute_distance_matrix(qf, gf, metric=metric, feat_norm=feat_norm).cpu().numpy()
    if rerank:
        q_q_dist = compute_distance_matrix(qf, qf, metric=metric, feat_norm=feat_norm).cpu().numpy()
        g_g_dist = compute_distance_matrix(gf, gf, metric=metric, feat_norm=feat_norm).cpu().numpy()
        distmat = re_ranking(q_g_dist, q_q_dist, g_g_dist)
    else:
        distmat = q_g_dist
    cmc, mAP = evaluate_rank(
        distmat,
        q_pids,
        g_pids,
        q_camids,
        g_camids,
        max_rank=max_rank,
        use_metric_cuhk03=use_metric_cuhk03,
        show_progress=show_progress,
        progress_desc=progress_desc,
    )
    return {
        "mAP": mAP * 100.0,
        "R1": float(cmc[0]) * 100.0,
        "R5": float(cmc[4]) * 100.0 if len(cmc) >= 5 else float("nan"),
        "R10": float(cmc[9]) * 100.0 if len(cmc) >= 10 else float("nan"),
    }
