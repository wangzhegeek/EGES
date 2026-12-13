"""单机(单GPU/CPU)EGES 训练入口.

用法:
    python scripts/run_single.py --data_path data/ --output_dir output/run \
        --epochs 5 --embedding_dim 128 --gpu 0 --visualize
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from eges.data import build_graph, generate_pairs, load_actions, split_sessions
from eges.train import EGESTrainer
from eges.utils import plot_loss_curve, save_embeddings, set_seed, visualize_embeddings
from eges.walker import Node2VecWalker


def parse_args():
    p = argparse.ArgumentParser(description="EGES 单机训练")
    p.add_argument("--data_path", type=str, default="data/")
    p.add_argument("--output_dir", type=str, default="output/single/")
    p.add_argument("--full_data", action="store_true", help="使用 action.csv 全量数据")
    p.add_argument("--p", type=float, default=0.25, help="node2vec 返回参数")
    p.add_argument("--q", type=float, default=2.0, help="node2vec 进出参数")
    p.add_argument("--walk_length", type=int, default=10)
    p.add_argument("--window_size", type=int, default=5)
    p.add_argument("--walks_per_node", type=int, default=10)
    p.add_argument("--embedding_dim", type=int, default=128)
    p.add_argument("--attention_hidden", type=int, default=64)
    p.add_argument("--num_neg", type=int, default=5)
    p.add_argument("--entropy_coef", type=float, default=0.0, help="注意力熵正则系数, 对抗注意力塌缩")
    p.add_argument("--feat_dropout", type=float, default=0.0, help="侧信息特征 dropout 概率(置 UNK)")
    p.add_argument("--attention_temperature", type=float, default=1.0, help="注意力温度, >1 更平滑")
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0, help="-1 表示 CPU")
    p.add_argument("--time_cut", type=float, default=30.0, help="会话切分时间阈值(分钟)")
    p.add_argument("--cut_type", type=int, default=2, help="触发会话切分的行为类型")
    p.add_argument("--walk_workers", type=int, default=None, help="游走并行进程数(numpy 后端)")
    p.add_argument("--walker_backend", type=str, default="auto", choices=["auto", "pyg", "numpy"],
                   help="游走后端: pyg=GPU(torch_cluster), numpy=纯numpy多进程")
    p.add_argument("--loader_workers", type=int, default=4)
    p.add_argument("--no_context_tie", action="store_true", help="输出嵌入与商品嵌入不共享")
    p.add_argument("--visualize", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu}") if (args.gpu >= 0 and torch.cuda.is_available()) else torch.device("cpu")
    print(f"设备: {device}")

    # 1. 数据 -> 会话 -> 图
    t0 = time.time()
    action_file = "action.csv" if args.full_data else "action_head.csv"
    df = load_actions(os.path.join(args.data_path, action_file))
    sessions = split_sessions(df, time_cut=args.time_cut, cut_type=args.cut_type)
    print(f"行为 {len(df)} 行 -> 会话 {len(sessions)} 个, 耗时 {time.time()-t0:.1f}s")

    graph = build_graph(sessions, os.path.join(args.data_path, "jdata_product.csv"))
    unk = int((graph.side_features == 0).all(axis=1).sum())
    print(
        f"图: {graph.num_nodes} 节点 / {graph.num_edges} 边; "
        f"侧信息词表 {dict(zip(graph.side_names, graph.side_vocab_sizes))}; 无侧信息节点 {unk}"
    )

    # 2. node2vec 游走 -> 样本对
    t0 = time.time()
    walker = Node2VecWalker(graph, p=args.p, q=args.q, seed=args.seed, backend=args.walker_backend)
    walks = walker.generate(args.walks_per_node, args.walk_length, workers=args.walk_workers)
    centers, contexts = generate_pairs(walks, args.window_size)
    print(f"游走 {walks.shape[0]} 条 -> 样本对 {len(centers)}, 耗时 {time.time()-t0:.1f}s")

    # 3. 训练
    trainer = EGESTrainer(
        graph,
        embedding_dim=args.embedding_dim,
        attention_hidden=args.attention_hidden,
        lr=args.lr,
        num_neg=args.num_neg,
        tie_context=not args.no_context_tie,
        entropy_coef=args.entropy_coef,
        feat_dropout=args.feat_dropout,
        attention_temperature=args.attention_temperature,
        seed=args.seed,
        device=device,
    )
    t0 = time.time()
    losses = trainer.fit(
        centers, contexts,
        epochs=args.epochs, batch_size=args.batch_size, num_workers=args.loader_workers,
    )
    print(f"训练完成, 耗时 {time.time()-t0:.1f}s")

    # 4. 导出
    out = args.output_dir
    os.makedirs(out, exist_ok=True)
    trainer.save_checkpoint(os.path.join(out, "checkpoints", "model_final.pt"))
    emb = trainer.embed_all()
    att = trainer.attention_stats()
    paths = save_embeddings(
        graph.node_ids, emb, os.path.join(out, "embedding"),
        attention=att,
        feature_names=("item",) + tuple(graph.side_names),
    )
    print(f"平均注意力: {dict(zip(('item',) + tuple(graph.side_names), np.round(att, 4)))}")
    print(f"嵌入已保存: {paths['npz']}")
    plot_loss_curve(losses, out)
    if args.visualize:
        pngs = visualize_embeddings(
            graph.node_ids, emb,
            os.path.join(args.data_path, "jdata_product.csv"),
            os.path.join(out, "embedding", "plots"),
        )
        print(f"可视化: {pngs}")
    print("完成 ✓")


if __name__ == "__main__":
    main()