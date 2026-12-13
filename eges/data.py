"""数据管道: 会话切分 / 商品图构建 / 侧信息重索引 / 样本对与负采样表.

旧实现的主要数据问题都在这里修复:
- 侧信息原始值(如 brand=9167)必须重索引到 1..K, 0 保留给 UNK;
  旧代码直接拿原始大 ID 查表并 clamp, 属于静默数据损坏.
- 节点原始 sku_id 与内部索引严格分离, 不再 clamp 混用.
- 行为文件带 BOM 头, 需要 encoding='utf-8-sig'.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


# --------------------------------------------------------------------- 会话

def load_actions(path: str, use_type: Sequence[int] = (1, 2, 3, 5)) -> pd.DataFrame:
    """读取用户行为数据并按 (user_id, action_time) 排序.

    use_type 为 None 表示不过滤行为类型.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["action_time"] = pd.to_datetime(df["action_time"])
    if use_type is not None:
        df = df[df["type"].isin(list(use_type))]
    df = df.sort_values(["user_id", "action_time"], kind="mergesort").reset_index(drop=True)
    return df


def split_sessions(
    df: pd.DataFrame,
    time_cut: float = 30.0,
    cut_type: int = 2,
) -> List[np.ndarray]:
    """按用户切分行为序列, 以下任一条件触发会话结束:
    - 当前行为类型 == cut_type (加购等强意图行为)
    - 与下一条行为的时间差 > time_cut 分钟
    - 用户序列结束
    """
    sessions: List[np.ndarray] = []
    gap_limit = np.timedelta64(int(time_cut * 60), "s")
    for _, g in df.groupby("user_id", sort=False):
        skus = g["sku_id"].to_numpy()
        times = g["action_time"].to_numpy()
        types = g["type"].to_numpy()
        cur: List[int] = []
        n = len(skus)
        for i in range(n):
            cur.append(int(skus[i]))
            is_last = i == n - 1
            is_cut = types[i] == cut_type
            big_gap = (not is_last) and (times[i + 1] - times[i]) > gap_limit
            if is_last or is_cut or big_gap:
                sessions.append(np.asarray(cur, dtype=np.int64))
                cur = []
    return sessions


# --------------------------------------------------------------------- 图

@dataclass
class ItemGraph:
    """带权无向商品图 + 与节点对齐的侧信息."""

    num_nodes: int
    node_ids: np.ndarray                    # [V] 原始 sku_id, 升序
    node_to_idx: Dict[int, int]
    neighbors: List[np.ndarray]             # 邻接表
    weights: List[np.ndarray]               # 边权(共现次数), 与 neighbors 对齐
    degrees: np.ndarray                      # [V]
    side_names: Tuple[str, ...]
    side_features: np.ndarray               # [V, S] 重索引特征, 0 = UNK
    side_vocab_sizes: np.ndarray            # [S] 词表大小(含 UNK)
    side_maps: List[Dict[int, int]]         # 每列 原始值 -> id, id 从 1 开始

    @property
    def num_edges(self) -> int:
        return int(sum(len(n) for n in self.neighbors)) // 2


def extract_edge_counter(sessions: Sequence[np.ndarray]) -> Tuple[Counter, set]:
    """会话 -> (无向边计数器, 节点集合). 相邻共现商品连边, 权重 = 共现次数."""
    node_set: set = set()
    edge_counter: Counter = Counter()
    for s in sessions:
        if len(s) < 2:
            continue
        node_set.update(int(x) for x in s)
        for a, b in zip(s[:-1], s[1:]):
            if a != b:
                edge_counter[(min(int(a), int(b)), max(int(a), int(b)))] += 1
    return edge_counter, node_set


def graph_from_edge_counter(
    edge_counter: Counter,
    node_set: set,
    products_csv: str | None = None,
    side_names: Tuple[str, ...] = ("cate", "brand", "shop_id"),
) -> ItemGraph:
    """由边计数器直接建图 (供链路预测等需要自定义边集的场景复用).

    侧信息词表基于 *全部商品表* 构建(与训练节点无关), 因此天然支持
    流式场景下新增节点复用同一套特征嵌入.
    """
    if not node_set:
        raise ValueError("节点集合为空, 无法建图")

    node_ids = np.array(sorted(node_set), dtype=np.int64)
    node_to_idx = {int(v): i for i, v in enumerate(node_ids)}
    V = len(node_ids)

    adj: List[Dict[int, float]] = [dict() for _ in range(V)]
    for (a, b), w in edge_counter.items():
        u, v = node_to_idx[a], node_to_idx[b]
        adj[u][v] = adj[u].get(v, 0.0) + w
        adj[v][u] = adj[v].get(u, 0.0) + w

    neighbors = [np.array(sorted(a.keys()), dtype=np.int64) for a in adj]
    weights = [
        np.array([a[int(x)] for x in nbrs], dtype=np.float64)
        for a, nbrs in zip(adj, neighbors)
    ]
    degrees = np.array([len(a) for a in adj], dtype=np.int64)

    S = len(side_names)
    side_features = np.zeros((V, S), dtype=np.int64)
    side_vocab_sizes = np.ones(S, dtype=np.int64)
    side_maps: List[Dict[int, int]] = [dict() for _ in range(S)]

    if products_csv is not None:
        side_features, side_vocab_sizes, side_maps = build_side_info(
            node_ids, products_csv, side_names
        )

    return ItemGraph(
        num_nodes=V,
        node_ids=node_ids,
        node_to_idx=node_to_idx,
        neighbors=neighbors,
        weights=weights,
        degrees=degrees,
        side_names=tuple(side_names),
        side_features=side_features,
        side_vocab_sizes=side_vocab_sizes,
        side_maps=side_maps,
    )


def build_graph(
    sessions: Sequence[np.ndarray],
    products_csv: str | None = None,
    side_names: Tuple[str, ...] = ("cate", "brand", "shop_id"),
) -> ItemGraph:
    """由会话序列构建带权无向图 + 侧信息 (extract_edge_counter + graph_from_edge_counter)."""
    edge_counter, node_set = extract_edge_counter(sessions)
    return graph_from_edge_counter(edge_counter, node_set, products_csv, side_names)


def build_side_info(
    node_ids: np.ndarray,
    products_csv: str,
    side_names: Tuple[str, ...] = ("cate", "brand", "shop_id"),
):
    """为给定节点构建重索引侧信息.

    词表基于全部商品构建(1..K, 0=UNK), 与训练节点无关, 因此流式场景
    新增节点可以复用同一套特征嵌入.

    返回 (side_features [V,S], side_vocab_sizes [S], side_maps).
    """
    products = pd.read_csv(products_csv, encoding="utf-8-sig").drop_duplicates("sku_id")
    S = len(side_names)
    V = len(node_ids)
    side_features = np.zeros((V, S), dtype=np.int64)
    side_vocab_sizes = np.ones(S, dtype=np.int64)
    side_maps: List[Dict[int, int]] = [dict() for _ in range(S)]

    for j, name in enumerate(side_names):
        if name not in products.columns:
            continue
        # 1) 全量商品建词表
        mapping = side_maps[j]
        for val in products[name].to_numpy():
            if not pd.isna(val):
                v = int(val)
                if v not in mapping:
                    mapping[v] = len(mapping) + 1
        side_vocab_sizes[j] = len(mapping) + 1  # +1 给 UNK(0)
        # 2) 节点填特征, 查不到 -> 0 (UNK)
        raw = {
            int(s): int(v)
            for s, v in zip(products["sku_id"].to_numpy(), products[name].to_numpy())
            if not pd.isna(v)
        }
        feat = np.zeros(V, dtype=np.int64)
        for i, sku in enumerate(node_ids):
            v = raw.get(int(sku))
            if v is not None and v in mapping:
                feat[i] = mapping[v]
        side_features[:, j] = feat
    return side_features, side_vocab_sizes, side_maps


# ----------------------------------------------------------------- 样本对

def generate_pairs(walks: np.ndarray, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """由游走矩阵生成 (center, context) skip-gram 样本对.

    walks: [N, L] int64, 提前结束的游走以 -1 填充.
    对每个偏移 w in [1, window_size], 生成 (i, i+w) 与 (i+w, i) 两个方向,
    并剔除含填充位的样本. 返回 centers [M], contexts [M] (内部节点索引).
    """
    if walks.size == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    L = walks.shape[1]
    c_parts: List[np.ndarray] = []
    x_parts: List[np.ndarray] = []
    for w in range(1, min(window_size, L - 1) + 1):
        a, b = walks[:, :-w], walks[:, w:]
        valid = (a >= 0) & (b >= 0) & (a != b)   # 剔除填充位与自环
        c_parts.append(a[valid])   # (i, i+w)
        x_parts.append(b[valid])
        c_parts.append(b[valid])   # (i+w, i) 反向
        x_parts.append(a[valid])
    return np.concatenate(c_parts), np.concatenate(x_parts)


def build_negative_table(
    degrees: np.ndarray,
    power: float = 0.75,
    table_size: int = 1_000_000,
    seed: int = 42,
) -> np.ndarray:
    """按 degree^power 分布构建负采样表 (word2vec unigram table)."""
    probs = np.power(degrees.astype(np.float64), power)
    s = probs.sum()
    if s <= 0:
        probs = np.full(len(degrees), 1.0)
        s = probs.sum()
    probs = probs / s
    rng = np.random.default_rng(seed)
    return rng.choice(len(degrees), size=table_size, p=probs)