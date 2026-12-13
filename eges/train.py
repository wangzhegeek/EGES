"""训练器: 样本对数据集 / GPU 负采样 / 单机与标准 DDP 训练 / 嵌入导出 / checkpoint.

相对旧实现的改进:
- 侧信息融合参与训练并产生梯度 (旧版只训 Node2Vec, 侧信息嵌入从未被训练).
- 多卡用标准 DistributedDataParallel + DistributedSampler 做真正的梯度同步
  (旧版是各进程独立训练 + 每 epoch 手动平均参数, README 里的
  --sync_gradients 参数也不存在).
- 无效样本在建图阶段就被排除, 全程没有任何 clamp 兜底.
"""

from __future__ import annotations

import os
from typing import Callable, List, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .data import ItemGraph, build_negative_table
from .model import EGESModel


class PairDataset(Dataset):
    """(center, context) 样本对, 值均为内部节点索引."""

    def __init__(self, centers: np.ndarray, contexts: np.ndarray):
        assert len(centers) == len(contexts)
        self._c = centers
        self._x = contexts

    def __len__(self):
        return len(self._c)

    def __getitem__(self, i):
        return int(self._c[i]), int(self._x[i])


class EGESTrainer:
    def __init__(
        self,
        graph: ItemGraph,
        embedding_dim: int = 128,
        attention_hidden: int = 64,
        lr: float = 1e-3,
        num_neg: int = 5,
        neg_power: float = 0.75,
        tie_context: bool = True,
        entropy_coef: float = 0.0,
        feat_dropout: float = 0.0,
        attention_temperature: float = 1.0,
        seed: int = 42,
        device: torch.device | None = None,
        distributed: bool = False,
    ):
        self.graph = graph
        self.lr = lr
        self.num_neg = num_neg
        self.seed = seed
        self.distributed = distributed
        self.entropy_coef = float(entropy_coef)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = EGESModel(
            num_nodes=graph.num_nodes,
            side_vocab_sizes=graph.side_vocab_sizes,
            embedding_dim=embedding_dim,
            attention_hidden=attention_hidden,
            tie_context=tie_context,
            entropy_coef=entropy_coef,
            feat_dropout=feat_dropout,
            attention_temperature=attention_temperature,
        ).to(self.device)

        if distributed:
            dd_kwargs = (
                {"device_ids": [self.device.index]} if self.device.type == "cuda" else {}
            )
            self.model = DDP(self.model, **dd_kwargs)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self._feat_matrix = torch.as_tensor(graph.side_features, dtype=torch.long, device=self.device)
        self._neg_table = torch.as_tensor(
            build_negative_table(graph.degrees, power=neg_power, seed=seed),
            dtype=torch.long,
            device=self.device,
        )

    # ------------------------------------------------------------- 内部工具
    def _raw(self) -> EGESModel:
        """DDP 包装下取原始模型."""
        return self.model.module if self.distributed else self.model

    # ----------------------------------------------------------------- 训练
    def fit(
        self,
        centers: np.ndarray,
        contexts: np.ndarray,
        epochs: int = 5,
        batch_size: int = 4096,
        num_workers: int = 4,
        log: Callable[[str], None] = print,
    ) -> List[float]:
        dataset = PairDataset(centers, contexts)
        sampler = DistributedSampler(dataset, shuffle=True) if self.distributed else None
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=num_workers > 0,
        )
        T = self._neg_table.numel()
        losses: List[float] = []
        for epoch in range(epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            self.model.train()
            total, seen = 0.0, 0
            for center, context in loader:
                center = center.to(self.device, non_blocking=True)
                context = context.to(self.device, non_blocking=True)
                feats = self._feat_matrix[center]
                h, att = self.model(center, feats)
                negs = self._neg_table[
                    torch.randint(T, (center.numel(), self.num_neg), device=self.device)
                ]
                loss = self._raw().sgns_loss(h, context, negs)
                if self.entropy_coef > 0:
                    # 熵正则: 鼓励注意力分布不过度集中 (对抗塌缩)
                    loss = loss - self.entropy_coef * self._raw().attention_entropy(att).mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()
                total += loss.item() * center.numel()
                seen += center.numel()
            epoch_loss = total / max(seen, 1)
            losses.append(epoch_loss)
            log(f"  epoch {epoch + 1}/{epochs}  loss={epoch_loss:.4f}")
        return losses

    # ------------------------------------------------------------ 嵌入导出
    @torch.no_grad()
    def embed_all(self, batch: int = 8192) -> np.ndarray:
        """导出全部节点的注意力融合表示 H_v, [V, D]."""
        model = self._raw()
        model.eval()
        out = np.empty((self.graph.num_nodes, model.embedding_dim), dtype=np.float32)
        for i in range(0, self.graph.num_nodes, batch):
            idx = torch.arange(i, min(i + batch, self.graph.num_nodes), device=self.device)
            feats = self._feat_matrix[idx]
            h, _ = model(idx, feats)
            out[i : i + idx.numel()] = h.detach().cpu().numpy()
        return out

    @torch.no_grad()
    def attention_stats(self, batch: int = 8192) -> np.ndarray:
        """每个特征的平均注意力权重, [F]. 顺序: item + side_names."""
        model = self._raw()
        model.eval()
        total = torch.zeros(model.num_feats, dtype=torch.float64, device=self.device)
        n = 0
        for i in range(0, self.graph.num_nodes, batch):
            idx = torch.arange(i, min(i + batch, self.graph.num_nodes), device=self.device)
            feats = self._feat_matrix[idx]
            _, att = model(idx, feats)
            total += att.double().sum(dim=0)
            n += idx.numel()
        return (total / max(n, 1)).cpu().numpy()

    # ------------------------------------------------------------ checkpoint
    def save_checkpoint(self, path: str):
        model = self._raw()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "node_ids": self.graph.node_ids,
                "side_names": self.graph.side_names,
                "side_vocab_sizes": self.graph.side_vocab_sizes,
                "side_maps": self.graph.side_maps,
                "config": {
                    "embedding_dim": model.embedding_dim,
                    "num_feats": model.num_feats,
                    "tie_context": model.tie_context,
                },
            },
            path,
        )

    @staticmethod
    def load_checkpoint(path: str, device: torch.device | None = None):
        """加载 checkpoint, 返回 (model, meta); 供下游推理/研究使用."""
        device = device or torch.device("cpu")
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        model = EGESModel(
            num_nodes=len(ckpt["node_ids"]),
            side_vocab_sizes=ckpt["side_vocab_sizes"],
            embedding_dim=cfg["embedding_dim"],
            tie_context=cfg["tie_context"],
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        return model, ckpt