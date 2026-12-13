"""EGES 嵌入评估套件: 三个独立视角.

1. 链路预测 (结构视角): hold-out 一部分边, 看嵌入能否恢复它们
   -> AUC / Hits@K / MRR. 与训练目标独立, 不容易"自我感觉良好".
2. 语义一致性 (解释性视角): top-K 近邻的侧信息纯度、k-means 聚类与
   cate 标签的 NMI. 注意侧信息本身是模型输入, 指标会偏乐观.
3. Session 召回 (下游视角, 最有说服力): 按时间切分训练/测试, 用锚点
   商品召回 top-K, 对比 EGES / 无侧信息 ablation / 热门度基线,
   并按锚点活跃度分桶 -- EGES 论文的核心主张是"侧信息帮助长尾商品",
   所以侧信息的增益应该集中在低活跃度桶.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def normalize(emb: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(emb, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return emb / n


# ---------------------------------------------------------------- 链路预测

def rank_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Mann-Whitney U: AUC = P(pos > neg) + 0.5 * P(pos == neg)."""
    all_scores = np.concatenate([pos_scores, neg_scores])
    order = all_scores.argsort(kind="mergesort")
    ranks = np.empty(len(all_scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(all_scores) + 1)
    # 并列分数取平均秩
    sorted_scores = all_scores[order]
    uniq, start, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    for s, c in zip(start, counts):
        if c > 1:
            ranks[order[s : s + c]] = s + (c + 1) / 2.0
    npos, nneg = len(pos_scores), len(neg_scores)
    r_pos = ranks[:npos].sum()
    return float((r_pos - npos * (npos + 1) / 2) / (npos * nneg))


def link_prediction_metrics(
    emb: np.ndarray,
    pos_pairs: np.ndarray,      # [P, 2] 内部索引
    neg_pairs: np.ndarray,      # [P, M, 2] 每条正边对应 M 条负边
    k: int = 20,
) -> Dict[str, float]:
    """对每条 hold-out 正边, 在它自己的 M 条负边里排名."""
    norm = normalize(emb)

    def score(pairs):
        return (norm[pairs[:, 0]] * norm[pairs[:, 1]]).sum(axis=1)

    pos = score(pos_pairs)                                            # [P]
    P, M = neg_pairs.shape[:2]
    neg = score(neg_pairs.reshape(P * M, 2)).reshape(P, M)            # [P, M]

    auc = rank_auc(pos, neg.reshape(-1))
    ranks = (neg > pos[:, None]).sum(axis=1) + 1                      # [P]
    return {
        "auc": auc,
        f"hits@{k}": float((ranks <= k).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "n_eval": int(P),
    }


def sample_neg_pairs(
    pos_pairs: np.ndarray,
    num_nodes: int,
    adj_sets: Sequence[set],
    m: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """为每条正边 (u,v) 采 m 条负边 (u, v'), 要求 v' 不与 u 相邻."""
    rng = np.random.default_rng(seed)
    P = len(pos_pairs)
    out = np.empty((P, m, 2), dtype=np.int64)
    for i in range(P):
        u = int(pos_pairs[i, 0])
        u_adj = adj_sets[u]
        cnt = 0
        while cnt < m:
            cand = rng.integers(0, num_nodes, size=m * 2)
            for v in cand:
                if v != u and int(v) not in u_adj:
                    out[i, cnt, 0], out[i, cnt, 1] = u, int(v)
                    cnt += 1
                    if cnt == m:
                        break
        # 对称方向也判一下 (u,v) 与 (v,u) 视为同一条边 -> 无向图 adj_sets 双向都有, 已覆盖
    return out


# ---------------------------------------------------------------- 语义一致性

def purity_at_k(
    emb: np.ndarray,
    labels: np.ndarray,       # [V] 侧信息 id, 0 = UNK(跳过)
    k: int = 20,
    sample: int = 3000,
    seed: int = 42,
) -> float:
    """随机采样的节点中, top-K 余弦近邻与其同标签的平均比例."""
    valid = np.where(labels > 0)[0]
    if len(valid) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    sel = valid if len(valid) <= sample else rng.choice(valid, sample, replace=False)
    norm = normalize(emb)
    sims = norm[sel] @ norm.T
    sims[np.arange(len(sel)), sel] = -np.inf
    topk = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    lab = labels[sel]
    return float((labels[topk] == lab[:, None]).mean())


def cluster_nmi(
    emb: np.ndarray,
    labels: np.ndarray,
    k: int | None = None,
    sample: int = 20000,
    seed: int = 42,
) -> float:
    """k-means 聚类结果与真实标签的归一化互信息."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score

    valid = np.where(labels > 0)[0]
    if len(valid) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    sel = valid if len(valid) <= sample else rng.choice(valid, sample, replace=False)
    n_clusters = k or len(np.unique(labels[sel]))
    pred = KMeans(n_clusters=n_clusters, random_state=seed, n_init=4).fit_predict(emb[sel])
    return float(normalized_mutual_info_score(labels[sel], pred))


# ---------------------------------------------------------------- Session 召回

def _empty_hits(k_list: Sequence[int]) -> Dict[int, int]:
    return {k: 0 for k in k_list}


def recall_from_embedding(
    emb: np.ndarray,
    node_to_idx: Dict[int, int],
    degrees: np.ndarray,
    test_sessions: Sequence[np.ndarray],
    k_list: Tuple[int, ...] = (10, 20, 50),
    tail_bins: Tuple[Tuple[int, int], ...] = ((1, 2), (3, 10), (11, 10**9)),
) -> Dict:
    """用锚点商品的 embedding 召回 top-K, 看会话后续商品是否命中.

    返回总体 Recall@K / MRR, 以及按锚点(训练图中的)度数分桶的 Recall@max(k_list).
    """
    norm = normalize(emb)
    max_k = max(k_list)
    V = emb.shape[0]

    n_eval = 0
    hits = _empty_hits(k_list)
    mrr_sum = 0.0
    bins = {f"deg{lo}-{hi if hi < 10**9 else '+'}": [0, _empty_hits([max_k])] for lo, hi in tail_bins}

    for s in test_sessions:
        if len(s) < 2:
            continue
        anchor = int(s[0])
        if anchor not in node_to_idx:
            continue
        targets = {node_to_idx[int(x)] for x in s[1:] if int(x) in node_to_idx and int(x) != anchor}
        if not targets:
            continue
        a = node_to_idx[anchor]
        sims = norm[a] @ norm.T
        sims[a] = -np.inf
        # 全量排名(不只看 top-K), 避免选择偏差
        ranks = np.array([float((sims > sims[t]).sum()) + 1.0 for t in targets])
        best = ranks.min()
        n_eval += 1
        mrr_sum += 1.0 / best
        for k in k_list:
            if best <= k:
                hits[k] += 1
        for lo, hi in tail_bins:
            d = int(degrees[a])
            if lo <= d <= hi:
                key = f"deg{lo}-{hi if hi < 10**9 else '+'}"
                bins[key][0] += 1
                if best <= max_k:
                    bins[key][1][max_k] += 1
                break

    result = {
        "n_sessions": n_eval,
        "mrr": mrr_sum / max(n_eval, 1),
        **{f"recall@{k}": hits[k] / max(n_eval, 1) for k in k_list},
    }
    for key, (cnt, h) in bins.items():
        result[f"{key}_recall@{max_k}"] = h[max_k] / max(cnt, 1) if cnt else float("nan")
        result[f"{key}_sessions"] = cnt
    return result


def recall_from_popularity(
    order: np.ndarray,          # [V] 按热度降序的内部索引
    node_to_idx: Dict[int, int],
    degrees: np.ndarray,
    test_sessions: Sequence[np.ndarray],
    k_list: Tuple[int, ...] = (10, 20, 50),
    tail_bins: Tuple[Tuple[int, int], ...] = ((1, 2), (3, 10), (11, 10**9)),
) -> Dict:
    """热门度基线: 全局按训练度数排序, 与锚点无关, 协议同上."""
    max_k = max(k_list)
    rank_of = np.empty(len(order), dtype=np.int64)
    rank_of[order] = np.arange(1, len(order) + 1)

    n_eval = 0
    hits = _empty_hits(k_list)
    mrr_sum = 0.0
    bins = {f"deg{lo}-{hi if hi < 10**9 else '+'}": [0, _empty_hits([max_k])] for lo, hi in tail_bins}

    for s in test_sessions:
        if len(s) < 2:
            continue
        anchor = int(s[0])
        if anchor not in node_to_idx:
            continue
        targets = {node_to_idx[int(x)] for x in s[1:] if int(x) in node_to_idx and int(x) != anchor}
        if not targets:
            continue
        a = node_to_idx[anchor]
        n_eval += 1
        ranks = np.array([rank_of[t] for t in targets])
        best = int(ranks.min())
        mrr_sum += 1.0 / best
        for k in k_list:
            if best <= k:
                hits[k] += 1
        for lo, hi in tail_bins:
            d = int(degrees[a])
            if lo <= d <= hi:
                key = f"deg{lo}-{hi if hi < 10**9 else '+'}"
                bins[key][0] += 1
                if best <= max_k:
                    bins[key][1][max_k] += 1
                break

    result = {
        "n_sessions": n_eval,
        "mrr": mrr_sum / max(n_eval, 1),
        **{f"recall@{k}": hits[k] / max(n_eval, 1) for k in k_list},
    }
    for key, (cnt, h) in bins.items():
        result[f"{key}_recall@{max_k}"] = h[max_k] / max(cnt, 1) if cnt else float("nan")
        result[f"{key}_sessions"] = cnt
    return result