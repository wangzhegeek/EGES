"""通用工具: 随机种子 / 损失曲线 / 嵌入导出与可视化."""

from __future__ import annotations

import os
import random
from typing import Dict, Sequence, Tuple

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_loss_curve(losses: Sequence[float], output_dir: str) -> str:
    """绘制 epoch 损失曲线, 返回图片路径."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(losses) + 1), losses, marker="o", color="tab:blue")
    plt.xlabel("epoch")
    plt.ylabel("SGNS loss")
    plt.title("Training Loss")
    plt.grid(True, alpha=0.4)
    path = os.path.join(output_dir, "loss_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def save_embeddings(
    node_ids: np.ndarray,
    embeddings: np.ndarray,
    out_dir: str,
    attention: np.ndarray | None = None,
    feature_names: Sequence[str] = ("item", "cate", "brand", "shop_id"),
) -> Dict[str, str]:
    """保存嵌入. 修复旧实现 np.save(字典) 需要 allow_pickle 才能读的问题:
    用 np.savez 显式存数组, node_ids 与 embeddings 行对齐.

    输出:
    - node_embeddings.npz  : node_ids / embeddings / mean_attention / feature_names
    - node_embeddings.txt  : 每行一个商品的向量 (与旧格式兼容)
    """
    os.makedirs(out_dir, exist_ok=True)
    payload = {"node_ids": node_ids, "embeddings": embeddings}
    if attention is not None:
        payload["mean_attention"] = attention
        payload["feature_names"] = np.array(list(feature_names))
    npz_path = os.path.join(out_dir, "node_embeddings.npz")
    np.savez(npz_path, **payload)

    txt_path = os.path.join(out_dir, "node_embeddings.txt")
    with open(txt_path, "w") as f:
        for row in embeddings:
            f.write(" ".join(f"{v:.6f}" for v in row) + "\n")
    return {"npz": npz_path, "txt": txt_path}


def load_embeddings(npz_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """读取 save_embeddings 的输出, 返回 (node_ids, embeddings)."""
    data = np.load(npz_path)
    return data["node_ids"], data["embeddings"]


def visualize_embeddings(
    node_ids: np.ndarray,
    embeddings: np.ndarray,
    products_csv: str,
    out_dir: str,
    max_points: int = 3000,
    max_legend: int = 12,
) -> Dict[str, str]:
    """t-SNE 二维投影, 按 cate / brand / shop 上色, 各存一张图.

    - 大图自动随机下采样到 max_points 个节点 (t-SNE 在数万点上太慢);
    - 图例只显示样本数最多的 max_legend 个类目, 其余归为 Other.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.manifold import TSNE

    os.makedirs(out_dir, exist_ok=True)
    products = pd.read_csv(products_csv, encoding="utf-8-sig").drop_duplicates("sku_id")
    info = {int(r.sku_id): r for r in products.itertuples(index=False)}

    rng = np.random.default_rng(42)
    if len(node_ids) > max_points:
        keep = rng.choice(len(node_ids), size=max_points, replace=False)
        node_ids, embeddings = node_ids[keep], embeddings[keep]

    proj = TSNE(n_components=2, init="pca", random_state=42).fit_transform(embeddings)

    paths: Dict[str, str] = {}
    for feat in ("cate", "brand", "shop_id"):
        groups: Dict[int, list] = {}
        for i, nid in enumerate(node_ids):
            row = info.get(int(nid))
            if row is not None:
                groups.setdefault(int(getattr(row, feat)), []).append(i)
        # 图例裁剪: 保留最大的 max_legend 组, 其余并入 Other
        if not groups:
            continue
        ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))
        main = dict(ordered[:max_legend])
        other_idx = [i for _, idxs in ordered[max_legend:] for i in idxs]

        plt.figure(figsize=(9, 7))
        for val, idxs in main.items():
            plt.scatter(proj[idxs, 0], proj[idxs, 1], s=6, alpha=0.6, label=str(val))
        if other_idx:
            plt.scatter(proj[other_idx, 0], proj[other_idx, 1], s=4, alpha=0.3, c="grey", label="Other")
        plt.title(f"{feat} distribution (t-SNE)")
        plt.legend(markerscale=2, fontsize=8)
        path = os.path.join(out_dir, f"{feat}_dist.png")
        plt.savefig(path, dpi=150)
        plt.close()
        paths[feat] = path
    return paths