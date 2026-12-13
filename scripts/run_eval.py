"""EGES 嵌入评估入口.

两种模式:
1) 对照实验 (默认): 时间切分数据, 现场训练 EGES / 无侧信息 ablation 两个模型,
   加上热门度基线, 输出三组对照指标:
     - session 召回 (Recall@K / MRR, 按锚点活跃度分桶看长尾增益)
     - 链路预测 (hold-out 边, AUC / Hits@K / MRR)
     - 语义一致性 (近邻纯度 / 聚类 NMI)

2) 评测已有嵌入: --embeddings 指向 node_embeddings.npz, 跳过训练,
   跑语义一致性 + 召回 (注意: 嵌入如果是在全量数据上训的, 召回指标会偏乐观).

用法:
    python scripts/run_eval.py --data_path data/ --output_dir output/eval --epochs 3
    python scripts/run_eval.py --mode embeddings --embeddings output/ddp/embedding/node_embeddings.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from eges.data import (
    extract_edge_counter,
    graph_from_edge_counter,
    load_actions,
    split_sessions,
    build_graph,
    generate_pairs,
)
from eges.evaluate import (
    cluster_nmi,
    link_prediction_metrics,
    purity_at_k,
    recall_from_embedding,
    recall_from_popularity,
    sample_neg_pairs,
)
from eges.train import EGESTrainer
from eges.utils import set_seed
from eges.walker import Node2VecWalker


def parse_args():
    p = argparse.ArgumentParser(description="EGES 嵌入评估")
    p.add_argument("--data_path", type=str, default="data/")
    p.add_argument("--output_dir", type=str, default="output/eval/")
    p.add_argument("--full_data", action="store_true")
    p.add_argument("--mode", type=str, default="experiment", choices=["experiment", "embeddings"])
    p.add_argument("--embeddings", type=str, default=None, help="mode=embeddings 时的 npz 路径")
    # 数据切分
    p.add_argument("--test_hours", type=float, default=24.0, help="召回实验的测试窗口(小时)")
    p.add_argument("--lp_test_ratio", type=float, default=0.2, help="链路预测 hold-out 比例")
    p.add_argument("--max_lp_pos", type=int, default=3000, help="链路预测最多评估的正边数")
    p.add_argument("--max_test_sessions", type=int, default=None)
    # 训练参数 (对照实验模式)
    p.add_argument("--embedding_dim", type=int, default=64)
    p.add_argument("--attention_hidden", type=int, default=64)
    p.add_argument("--p", type=float, default=0.25)
    p.add_argument("--q", type=float, default=2.0)
    p.add_argument("--walk_length", type=int, default=10)
    p.add_argument("--window_size", type=int, default=5)
    p.add_argument("--walks_per_node", type=int, default=5)
    p.add_argument("--num_neg", type=int, default=5)
    p.add_argument("--entropy_coef", type=float, default=0.0, help="注意力熵正则系数")
    p.add_argument("--feat_dropout", type=float, default=0.0, help="侧信息 dropout 概率")
    p.add_argument("--attention_temperature", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0, help="-1 表示 CPU")
    p.add_argument("--k_list", type=int, nargs="+", default=[10, 20, 50])
    return p.parse_args()


# ------------------------------------------------------------------ 训练助手

def train_one(graph, args, device, label):
    """游走 -> 样本对 -> 训练 -> 返回融合嵌入."""
    t0 = time.time()
    walker = Node2VecWalker(graph, p=args.p, q=args.q, seed=args.seed)
    walks = walker.generate(args.walks_per_node, args.walk_length)
    centers, contexts = generate_pairs(walks, args.window_size)
    trainer = EGESTrainer(
        graph,
        embedding_dim=args.embedding_dim,
        attention_hidden=args.attention_hidden,
        lr=args.lr,
        num_neg=args.num_neg,
        entropy_coef=args.entropy_coef,
        feat_dropout=args.feat_dropout,
        attention_temperature=args.attention_temperature,
        seed=args.seed,
        device=device,
    )
    print(f"[{label}] 样本对 {len(centers)}, 训练 {args.epochs} epoch ...")
    trainer.fit(centers, contexts, epochs=args.epochs, batch_size=args.batch_size,
                num_workers=2, log=lambda m: print(f"[{label}] {m}"))
    emb = trainer.embed_all()
    print(f"[{label}] 完成, 耗时 {time.time()-t0:.1f}s")
    return emb


def fmt_row(name, m, keys):
    return [name] + [f"{m.get(k, float('nan')):.4f}" if isinstance(m.get(k), float) else str(m.get(k, "-")) for k in keys]


def print_table(title, header, rows):
    print(f"\n== {title} ==")
    print(" | ".join(f"{h:>14}" for h in header))
    for r in rows:
        print(" | ".join(f"{c:>14}" for c in r))


# ------------------------------------------------------------------ 实验

def run_experiment(args, device, products_csv, action_file):
    report: dict = {"config": vars(args)}
    k_list = tuple(args.k_list)
    max_k = max(k_list)

    df = load_actions(os.path.join(args.data_path, action_file))
    cutoff = df["action_time"].max() - pd_timedelta(args.test_hours)
    train_df = df[df["action_time"] < cutoff]
    test_df = df[df["action_time"] >= cutoff]
    print(f"训练 {len(train_df)} 行 / 测试 {len(test_df)} 行 (测试窗口 {args.test_hours}h)")

    sessions_train = split_sessions(train_df)
    sessions_test = split_sessions(test_df)
    if args.max_test_sessions:
        sessions_test = sessions_test[: args.max_test_sessions]
    print(f"训练会话 {len(sessions_train)} / 测试会话 {len(sessions_test)}")

    # ---- 实验 1: session 召回 (EGES vs ablation vs 热门度)
    print("\n[实验 1] session 召回对照")
    graph_eges = build_graph(sessions_train, products_csv)
    graph_abl = build_graph(sessions_train, None, ())  # 无侧信息: num_feats=1, 纯 item 嵌入
    assert (graph_eges.node_ids == graph_abl.node_ids).all()

    emb_eges = train_one(graph_eges, args, device, "EGES")
    emb_abl = train_one(graph_abl, args, device, "no-side-info")

    recall_eges = recall_from_embedding(emb_eges, graph_eges.node_to_idx, graph_eges.degrees, sessions_test, k_list)
    recall_abl = recall_from_embedding(emb_abl, graph_eges.node_to_idx, graph_eges.degrees, sessions_test, k_list)
    pop_order = np.argsort(-graph_eges.degrees)
    recall_pop = recall_from_popularity(pop_order, graph_eges.node_to_idx, graph_eges.degrees, sessions_test, k_list)

    report["recall"] = {"eges": recall_eges, "no_side_info": recall_abl, "popularity": recall_pop}

    # ---- 实验 2: 链路预测
    print("\n[实验 2] 链路预测 (hold-out 边)")
    edge_counter, _ = extract_edge_counter(sessions_train)
    edges = list(edge_counter.items())
    rng = np.random.default_rng(args.seed)
    rng.shuffle(edges)
    n_test = int(len(edges) * args.lp_test_ratio)
    test_edges, train_edges = edges[:n_test], edges[n_test:]

    train_counter = dict(train_edges)
    train_nodes = {u for e in train_counter for u in e}
    lp_graph_eges = graph_from_edge_counter(train_counter, train_nodes, products_csv)
    lp_graph_abl = graph_from_edge_counter(train_counter, train_nodes, None, ())
    print(f"hold-out 边 {n_test} 条, 训练图 {lp_graph_eges.num_nodes} 节点/{lp_graph_eges.num_edges} 边")

    lp_emb_eges = train_one(lp_graph_eges, args, device, "LP-EGES")
    lp_emb_abl = train_one(lp_graph_abl, args, device, "LP-ablation")

    # 正边: 两端都在训练图里
    pos = [
        (lp_graph_eges.node_to_idx[a], lp_graph_eges.node_to_idx[b])
        for (a, b), _ in test_edges
        if a in lp_graph_eges.node_to_idx and b in lp_graph_eges.node_to_idx
    ]
    rng.shuffle(pos)
    pos = pos[: args.max_lp_pos]
    pos_arr = np.array(pos, dtype=np.int64)
    adj_sets = [set(n.tolist()) for n in lp_graph_eges.neighbors]
    neg_arr = sample_neg_pairs(pos_arr, lp_graph_eges.num_nodes, adj_sets, m=50, seed=args.seed)

    lp_eges = link_prediction_metrics(lp_emb_eges, pos_arr, neg_arr, k=20)
    lp_abl = link_prediction_metrics(lp_emb_abl, pos_arr, neg_arr, k=20)
    report["link_prediction"] = {"eges": lp_eges, "no_side_info": lp_abl}

    # ---- 实验 3: 语义一致性 (在 EGES 嵌入上)
    print("\n[实验 3] 语义一致性")
    semantic = {}
    for j, name in enumerate(graph_eges.side_names):
        labels = graph_eges.side_features[:, j]
        semantic[f"purity@20_{name}"] = purity_at_k(emb_eges, labels, k=20)
    semantic["nmi_cate"] = cluster_nmi(emb_eges, graph_eges.side_features[:, 0])
    report["semantic"] = semantic

    return report


def pd_timedelta(hours):
    import pandas as pd
    return pd.Timedelta(hours=hours)


def run_embeddings_mode(args, device, products_csv, action_file):
    """评测已有 npz 嵌入: 语义一致性 + 召回对照(全量图口径, 偏乐观, 供参考)."""
    from eges.utils import load_embeddings

    report: dict = {"config": vars(args)}
    k_list = tuple(args.k_list)

    data = np.load(args.embeddings)
    node_ids, emb = data["node_ids"], data["embeddings"]
    print(f"载入嵌入: {emb.shape}, 来源 {args.embeddings}")

    # 重建全量图以获得对齐的 node_to_idx / degrees / 侧信息
    df = load_actions(os.path.join(args.data_path, action_file))
    sessions = split_sessions(df)
    graph = build_graph(sessions, products_csv)
    assert (graph.node_ids == node_ids).all(), "嵌入的节点集与当前数据重建的节点集不一致"

    semantic = {}
    for j, name in enumerate(graph.side_names):
        semantic[f"purity@20_{name}"] = purity_at_k(emb, graph.side_features[:, j], k=20)
    semantic["nmi_cate"] = cluster_nmi(emb, graph.side_features[:, 0])
    report["semantic"] = semantic

    cutoff = df["action_time"].max() - pd_timedelta(args.test_hours)
    test_sessions = split_sessions(df[df["action_time"] >= cutoff])
    recall_eges = recall_from_embedding(emb, graph.node_to_idx, graph.degrees, test_sessions, k_list)
    pop_order = np.argsort(-graph.degrees)
    recall_pop = recall_from_popularity(pop_order, graph.node_to_idx, graph.degrees, test_sessions, k_list)
    report["recall_in_sample"] = {"eges": recall_eges, "popularity": recall_pop,
                                  "note": "嵌入在全量数据上训练, 该召回指标偏乐观"}
    return report


def print_report(report):
    k_list = report["config"]["k_list"]
    max_k = max(k_list)
    if "recall" in report:
        rows = [
            fmt_row("EGES", report["recall"]["eges"], [f"recall@{k}" for k in k_list] + ["mrr", f"deg1-2_recall@{max_k}", f"deg3-10_recall@{max_k}", f"deg11-+_recall@{max_k}"]),
            fmt_row("no-side-info", report["recall"]["no_side_info"], [f"recall@{k}" for k in k_list] + ["mrr", f"deg1-2_recall@{max_k}", f"deg3-10_recall@{max_k}", f"deg11-+_recall@{max_k}"]),
            fmt_row("popularity", report["recall"]["popularity"], [f"recall@{k}" for k in k_list] + ["mrr", f"deg1-2_recall@{max_k}", f"deg3-10_recall@{max_k}", f"deg11-+_recall@{max_k}"]),
        ]
        print_table("Session 召回 (时间切分, 锚点活跃度分桶)",
                    ["model"] + [f"R@{k}" for k in k_list] + ["MRR", "长尾(1-2)", "中(3-10)", "头部(11+)"], rows)
    if "link_prediction" in report:
        rows = [
            fmt_row("EGES", report["link_prediction"]["eges"], ["auc", "hits@20", "mrr"]),
            fmt_row("no-side-info", report["link_prediction"]["no_side_info"], ["auc", "hits@20", "mrr"]),
        ]
        print_table("链路预测 (hold-out 边)", ["model", "AUC", "Hits@20", "MRR"], rows)
    if "semantic" in report:
        print_table("语义一致性", ["metric", "value"],
                    [[k, f"{v:.4f}" if v == v else "-"] for k, v in report["semantic"].items()])


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}") if (args.gpu >= 0 and torch.cuda.is_available()) else torch.device("cpu")
    print(f"设备: {device}")
    products_csv = os.path.join(args.data_path, "jdata_product.csv")
    action_file = "action.csv" if args.full_data else "action_head.csv"

    t0 = time.time()
    if args.mode == "embeddings":
        if not args.embeddings:
            sys.exit("mode=embeddings 需要 --embeddings 指向 node_embeddings.npz")
        report = run_embeddings_mode(args, device, products_csv, action_file)
    else:
        report = run_experiment(args, device, products_csv, action_file)

    print_report(report)
    report["elapsed_sec"] = round(time.time() - t0, 1)

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "eval_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n报告已保存: {out_json} (总耗时 {report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()