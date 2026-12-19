"""k-reciprocal re-ranking for person ReID evaluation.

Adapted from the common Zhong et al. CVPR 2017 implementation. Inputs are
distance matrices where smaller values indicate more similar samples.
"""
from __future__ import annotations

import numpy as np


def re_ranking(
    q_g_dist: np.ndarray,
    q_q_dist: np.ndarray,
    g_g_dist: np.ndarray,
    k1: int = 20,
    k2: int = 6,
    lambda_value: float = 0.3,
) -> np.ndarray:
    original_dist = np.concatenate(
        [
            np.concatenate([q_q_dist, q_g_dist], axis=1),
            np.concatenate([q_g_dist.T, g_g_dist], axis=1),
        ],
        axis=0,
    ).astype(np.float32)
    original_dist = np.power(original_dist, 2)
    col_max = np.max(original_dist, axis=0)
    col_max[col_max == 0] = 1.0
    original_dist = np.transpose(original_dist / col_max)

    all_num = original_dist.shape[0]
    query_num = q_g_dist.shape[0]
    gallery_num = q_g_dist.shape[1]
    V = np.zeros_like(original_dist, dtype=np.float32)
    initial_rank = np.argsort(original_dist, axis=1).astype(np.int32)

    for i in range(all_num):
        forward_k_neigh_index = initial_rank[i, : k1 + 1]
        backward_k_neigh_index = initial_rank[forward_k_neigh_index, : k1 + 1]
        fi = np.where(backward_k_neigh_index == i)[0]
        k_reciprocal_index = forward_k_neigh_index[fi]
        k_reciprocal_expansion_index = k_reciprocal_index
        for candidate in k_reciprocal_index:
            candidate_forward = initial_rank[candidate, : int(np.around(k1 / 2.0)) + 1]
            candidate_backward = initial_rank[candidate_forward, : int(np.around(k1 / 2.0)) + 1]
            fi_candidate = np.where(candidate_backward == candidate)[0]
            candidate_k_reciprocal = candidate_forward[fi_candidate]
            if len(np.intersect1d(candidate_k_reciprocal, k_reciprocal_index)) > 2.0 / 3 * len(candidate_k_reciprocal):
                k_reciprocal_expansion_index = np.append(
                    k_reciprocal_expansion_index, candidate_k_reciprocal
                )

        k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
        weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
        V[i, k_reciprocal_expansion_index] = weight / np.sum(weight)

    original_dist = original_dist[:query_num,]
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe
        del V_qe

    inv_index = []
    for i in range(all_num):
        inv_index.append(np.where(V[:, i] != 0)[0])

    jaccard_dist = np.zeros((query_num, gallery_num), dtype=np.float32)
    for i in range(query_num):
        temp_min = np.zeros((1, all_num), dtype=np.float32)
        ind_non_zero = np.where(V[i, :] != 0)[0]
        ind_images = [inv_index[ind] for ind in ind_non_zero]
        for j, ind in enumerate(ind_non_zero):
            temp_min[0, ind_images[j]] += np.minimum(V[i, ind], V[ind_images[j], ind])
        jaccard_dist[i] = 1 - temp_min[0, query_num:] / (2.0 - temp_min[0, query_num:])

    final_dist = jaccard_dist * (1 - lambda_value) + original_dist[:, query_num:] * lambda_value
    return final_dist
