"""EGES 模型: 每商品个性化的侧信息注意力融合 + SGNS 损失.

对每个商品 v (论文符号):
    h_v^(0)            : 商品自身嵌入
    h_v^(j), j=1..S    : 第 j 个侧信息 (cate/brand/shop) 的嵌入
    a_v = softmax( MLP( concat(h_v^(0), ..., h_v^(S)) ) )   <- 修复点 1
    H_v = sum_j a_v[j] * h_v^(j)                            <- 修复点 2

旧实现的两个核心 bug:
1. 注意力网络输入是常量 arange(feature_dim), 所有商品共享同一组注意力
   权重 -> 必须改为"该商品自己的全部嵌入拼接".
2. 融合方式是 node2vec_emb + feature_emb 的简单相加 -> 必须是注意力
   加权求和(含商品自身嵌入), 也就是论文里的 H_v.

训练目标: 带负采样的 skip-gram,
    L = -E[ log sigma(H_c . x_pos) + sum_k log sigma(-H_c . x_neg_k) ]
输出向量默认与商品自身嵌入共享 (tie_context, 论文 softmax 定义复用 h^0),
可选独立输出表 (tie_context=False, 更稳定的 SGNS 变体).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EGESModel(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        side_vocab_sizes,            # [S] 每个侧信息特征的词表大小(含 UNK)
        embedding_dim: int = 128,
        attention_hidden: int = 64,
        tie_context: bool = True,
        entropy_coef: float = 0.0,       # 注意力熵正则系数 (>0 鼓励注意力不塌缩)
        feat_dropout: float = 0.0,       # 训练时侧信息特征置 UNK 的概率
        attention_temperature: float = 1.0,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        self.num_feats = 1 + len(side_vocab_sizes)   # 商品自身 + S 个侧信息
        self.tie_context = tie_context
        self.entropy_coef = float(entropy_coef)
        self.feat_dropout = float(feat_dropout)
        self.attention_temperature = float(attention_temperature)

        # 商品自身嵌入 (也是 H_v 的 h^(0), 并在 tie_context=True 时兼作输出表)
        self.item_embedding = nn.Embedding(num_nodes, embedding_dim)
        # 侧信息嵌入; 词表下标 0 = UNK
        self.side_embeddings = nn.ModuleList(
            [nn.Embedding(int(size), embedding_dim) for size in side_vocab_sizes]
        )
        # 个性化注意力: 输入 = 该商品所有嵌入的拼接
        self.attention_mlp = nn.Sequential(
            nn.Linear(self.num_feats * embedding_dim, attention_hidden),
            nn.Tanh(),
            nn.Linear(attention_hidden, self.num_feats),
        )
        if not tie_context:
            self.context_embedding = nn.Embedding(num_nodes, embedding_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.item_embedding.weight)
        for emb in self.side_embeddings:
            nn.init.xavier_uniform_(emb.weight)
        if not self.tie_context:
            nn.init.xavier_uniform_(self.context_embedding.weight)

    # ----------------------------------------------------------------- API
    def context_table(self) -> nn.Embedding:
        """skip-gram 的输出嵌入表."""
        return self.item_embedding if self.tie_context else self.context_embedding

    def fuse(self, item_ids: torch.Tensor, side_feats: torch.Tensor):
        """注意力融合, 返回 (H_v [B,D], attention [B,F]).

        item_ids:  [B] 内部节点索引
        side_feats:[B,S] 重索引后的侧信息, 0 = UNK

        训练期两个抗塌缩机制:
        - feat_dropout: 以概率把某些侧信息列置为 UNK(0), 惩罚对单一特征的依赖,
          迫使模型让其余特征也保持可用;
        - 温度: logits / T, T > 1 让注意力更平滑.
        """
        if self.training and self.feat_dropout > 0 and side_feats.numel() > 0:
            keep = torch.rand(
                side_feats.shape, device=side_feats.device
            ) >= self.feat_dropout
            side_feats = side_feats * keep        # 置 0 = UNK

        parts = [self.item_embedding(item_ids)]
        for j, emb in enumerate(self.side_embeddings):
            parts.append(emb(side_feats[:, j]))
        stack = torch.stack(parts, dim=1)                                    # [B,F,D]
        logits = self.attention_mlp(stack.flatten(1))                       # [B,F]
        att = torch.softmax(logits / self.attention_temperature, dim=-1)    # [B,F]
        h = torch.einsum("bfd,bf->bd", stack, att)                           # [B,D]
        return h, att

    @staticmethod
    def attention_entropy(att: torch.Tensor) -> torch.Tensor:
        """每个样本注意力的熵, [B]. 均匀分布 = ln(F), 塌缩 -> 0."""
        return -(att * torch.log(att + 1e-9)).sum(dim=-1)

    def forward(self, item_ids: torch.Tensor, side_feats: torch.Tensor):
        return self.fuse(item_ids, side_feats)

    # ----------------------------------------------------------------- 损失
    def sgns_loss(
        self,
        h: torch.Tensor,             # [B,D] 中心商品融合表示
        pos_context: torch.Tensor,   # [B]   正样本内部索引
        neg_context: torch.Tensor,   # [B,K] 负样本内部索引
    ) -> torch.Tensor:
        ctx = self.context_table()
        pos = torch.einsum("bd,bd->b", h, ctx(pos_context))      # [B]
        neg = torch.einsum("bd,bkd->bk", h, ctx(neg_context))    # [B,K]
        return -(F.logsigmoid(pos).mean() + F.logsigmoid(-neg).mean())