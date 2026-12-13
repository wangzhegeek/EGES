"""流式(按时间窗口)EGES 训练: 图增长 + 嵌入热启动.

修复旧 stream_EGES.py 的核心缺陷:
- 图增长后新模型 state_dict 形状与旧模型不匹配, load_state_dict 报错,
  被 except 吞掉后打印"使用新初始化的模型继续" —— 实际上每个窗口都在
  从零开始, 完全没有增量训练. 这里通过"重建更大的表 + 显式拷贝旧节点
  权重"实现真正的热启动.
- 旧版保存嵌入时调用 forward() 不带参数, 只保存了 Node2Vec 矩阵且
  没有映射回原始 sku_id. 这里导出的是注意力融合表示 H_v 并附 node_ids.

注意: Adam 动量状态不跨窗口保留(节点表重建所致), 如需严格续训可降低
每窗口的 lr 抵消动量重启带来的扰动.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .data import ItemGraph, build_side_info, generate_pairs, split_sessions
from .train import EGESTrainer
from .walker import Node2VecWalker


@dataclass
class GraphAccumulator:
    """跨窗口累积节点与边权, 支持图增长."""

    node_to_idx: Dict[int, int] = field(default_factory=dict)
    node_ids: List[int] = field(default_factory=list)
    edge_counter: Counter = field(default_factory=Counter)

    def add_sessions(self, sessions: Sequence[np.ndarray]):
        for s in sessions:
            if len(s) < 2:
                continue
            for x in s:
                x = int(x)
                if x not in self.node_to_idx:
                    self.node_to_idx[x] = len(self.node_ids)
                    self.node_ids.append(x)
            for a, b in zip(s[:-1], s[1:]):
                if a != b:
                    u, v = self.node_to_idx[int(a)], self.node_to_idx[int(b)]
                    self.edge_counter[(min(u, v), max(u, v))] += 1

    def snapshot(
        self,
        products_csv: str | None,
        side_names: Tuple[str, ...] = ("cate", "brand", "shop_id"),
    ) -> ItemGraph:
        """用当前累积的节点/边重建 ItemGraph (含侧信息)."""
        V = len(self.node_ids)
        node_ids = np.array(self.node_ids, dtype=np.int64)
        adj: List[Dict[int, float]] = [dict() for _ in range(V)]
        for (u, v), w in self.edge_counter.items():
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
            num_nodes=V, node_ids=node_ids, node_to_idx=dict(self.node_to_idx),
            neighbors=neighbors, weights=weights, degrees=degrees,
            side_names=tuple(side_names),
            side_features=side_features,
            side_vocab_sizes=side_vocab_sizes,
            side_maps=side_maps,
        )


class StreamingEGES:
    """按时间窗口增量训练.

    每个窗口:
    1. 取窗口内行为 -> 会话 -> 累积进 GraphAccumulator;
    2. snapshot 出合并图, 若节点数增长则重建模型并热启动拷贝旧节点权重;
    3. 在合并图上重新游走采样, 用当前窗口会话产生的样本训练;
    4. 每 save_interval 个窗口保存 checkpoint 和嵌入.
    """

    def __init__(
        self,
        data_path: str,
        output_dir: str,
        products_csv: str,
        time_interval_hours: float = 1.0,
        save_interval: int = 10,
        embedding_dim: int = 128,
        attention_hidden: int = 64,
        walk_length: int = 10,
        window_size: int = 5,
        walks_per_node: int = 10,
        p: float = 1.0,
        q: float = 1.0,
        lr: float = 1e-3,
        num_neg: int = 5,
        batch_size: int = 4096,
        epochs_per_window: int = 1,
        seed: int = 42,
        device: torch.device | None = None,
        log=print,
    ):
        self.data_path = data_path
        self.output_dir = output_dir
        self.products_csv = products_csv
        self.time_interval = timedelta(hours=time_interval_hours)
        self.save_interval = save_interval
        self.embedding_dim = embedding_dim
        self.attention_hidden = attention_hidden
        self.walk_length = walk_length
        self.window_size = window_size
        self.walks_per_node = walks_per_node
        self.p, self.q = p, q
        self.lr = lr
        self.num_neg = num_neg
        self.batch_size = batch_size
        self.epochs = epochs_per_window
        self.seed = seed
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.log = log

        self.acc = GraphAccumulator()
        self.trainer: EGESTrainer | None = None
        self.window_count = 0
        self.loss_history: List[float] = []

        os.makedirs(output_dir, exist_ok=True)

    # -------------------------------------------------------------- 图与模型
    def _ensure_trainer(self, graph: ItemGraph):
        old = self.trainer
        new = EGESTrainer(
            graph,
            embedding_dim=self.embedding_dim,
            attention_hidden=self.attention_hidden,
            lr=self.lr,
            num_neg=self.num_neg,
            seed=self.seed,
            device=self.device,
        )
        if old is not None:
            om, nm = old._raw(), new._raw()
            V0 = min(om.num_nodes, nm.num_nodes)
            with torch.no_grad():
                # 商品自身嵌入热启动 (tie_context=True 时它同时是输出表)
                nm.item_embedding.weight[:V0] = om.item_embedding.weight[:V0]
                if not nm.tie_context and om.num_nodes == V0:
                    nm.context_embedding.weight[:V0] = om.context_embedding.weight[:V0]
                # 侧信息词表固定(基于全部商品), 形状不变, 整表拷贝
                for oe, ne in zip(om.side_embeddings, nm.side_embeddings):
                    ne.weight.copy_(oe.weight)
                nm.attention_mlp.load_state_dict(om.attention_mlp.state_dict())
        self.trainer = new

    # -------------------------------------------------------------- 单窗口
    def _process_window(self, window_df) -> bool:
        if window_df.empty:
            return False
        sessions = split_sessions(window_df)
        multi = [s for s in sessions if len(s) >= 2]
        if not multi:
            self.log("  窗口内无有效会话, 跳过")
            return False

        self.acc.add_sessions(multi)
        graph = self.acc.snapshot(self.products_csv)
        self._ensure_trainer(graph)

        walker = Node2VecWalker(graph, p=self.p, q=self.q, seed=self.seed + self.window_count)
        walks = walker.generate(self.walks_per_node, self.walk_length)
        centers, contexts = generate_pairs(walks, self.window_size)
        if len(centers) == 0:
            return False

        self.log(
            f"  节点 {graph.num_nodes}, 边 {graph.num_edges}, "
            f"样本对 {len(centers)}, 训练 {self.epochs} epoch..."
        )
        losses = self.trainer.fit(
            centers, contexts,
            epochs=self.epochs, batch_size=self.batch_size, num_workers=2,
            log=self.log,
        )
        self.loss_history.extend(losses)
        self.window_count += 1

        if self.window_count % self.save_interval == 0:
            self.save(self._tag())
        return True

    def _tag(self) -> str:
        import time as _t
        return f"w{self.window_count}_{_t.strftime('%Y%m%d_%H%M%S')}"

    # -------------------------------------------------------------- 保存
    def save(self, tag: str):
        ckpt_dir = os.path.join(self.output_dir, "checkpoints")
        emb_dir = os.path.join(self.output_dir, f"embeddings_{tag}")
        self.trainer.save_checkpoint(os.path.join(ckpt_dir, f"checkpoint_{tag}.pt"))
        emb = self.trainer.embed_all()
        np.savez(
            os.path.join(emb_dir, "node_embeddings.npz"),
            node_ids=self.trainer.graph.node_ids,
            embeddings=emb,
        )
        self.log(f"已保存 checkpoint 与嵌入: {tag}")

    # -------------------------------------------------------------- 主流程
    def run(self, action_df) -> List[float]:
        times = action_df["action_time"]
        t0, t1 = times.min(), times.max()
        self.log(f"数据时间范围: {t0} ~ {t1}")

        cur, wcount = t0, 0
        while cur < t1:
            nxt = min(cur + self.time_interval, t1)
            window = action_df[(times >= cur) & (times < nxt)] if nxt < t1 else \
                     action_df[(times >= cur) & (times <= t1)]
            wcount += 1
            self.log(f"[窗口 {wcount}] {cur} ~ {nxt}, 行数 {len(window)}")
            if not window.empty:
                self._process_window(window)
            cur = nxt

        if self.window_count > 0:
            self.save(self._tag() + "_final")
        return self.loss_history