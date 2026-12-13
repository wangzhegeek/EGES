"""EGES (Enhanced Graph Embedding with Side Information) 重构实现.

按 KDD'18 论文正确实现:
- 每个商品的自注意力融合: a_v = softmax(MLP(concat(h_v^0..h_v^S))), H_v = sum a_j h_j
- 带二阶偏置 (p, q) 的 node2vec 随机游走
- 带负采样的 skip-gram 训练目标
- 纯 PyTorch 实现, 无 torch_geometric 依赖
"""

from .data import (
    ItemGraph,
    build_graph,
    build_negative_table,
    generate_pairs,
    load_actions,
    split_sessions,
)
from .model import EGESModel
from .train import EGESTrainer
from .walker import Node2VecWalker

__version__ = "2.0.0"

__all__ = [
    "ItemGraph",
    "build_graph",
    "build_negative_table",
    "generate_pairs",
    "load_actions",
    "split_sessions",
    "EGESModel",
    "EGESTrainer",
    "Node2VecWalker",
    "__version__",
]