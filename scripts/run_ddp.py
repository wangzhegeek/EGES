"""多 GPU 分布式 EGES 训练 (标准 DDP, 真正的梯度同步).

用法:
    torchrun --nproc_per_node=2 scripts/run_ddp.py \
        --data_path data/ --output_dir output/ddp --epochs 5
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.distributed as dist

from eges.data import build_graph, generate_pairs, load_actions, split_sessions
from eges.train import EGESTrainer
from eges.utils import plot_loss_curve, save_embeddings, set_seed, visualize_embeddings
from eges.walker import Node2VecWalker


def parse_args():
    p = argparse.ArgumentParser(description="EGES DDP 多卡训练 (torchrun 启动)")
    p.add_argument("--data_path", type=str, default="data/")
    p.add_argument("--output_dir", type=str, default="output/ddp/")
    p.add_argument("--full_data", action="store_true")
    p.add_argument("--p", type=float, default=0.25)
    p.add_argument("--q", type=float, default=2.0)
    p.add_argument("--walk_length", type=int, default=10)
    p.add_argument("--window_size", type=int, default=5)
    p.add_argument("--walks_per_node", type=int, default=10)
    p.add_argument("--embedding_dim", type=int, default=128)
    p.add_argument("--attention_hidden", type=int, default=64)
    p.add_argument("--num_neg", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=4096, help="每卡批次大小")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time_cut", type=float, default=30.0)
    p.add_argument("--cut_type", type=int, default=2)
    p.add_argument("--walk_workers", type=int, default=None)
    p.add_argument("--walker_backend", type=str, default="auto", choices=["auto", "pyg", "numpy"],
                   help="游走后端: pyg=GPU(torch_cluster), numpy=纯numpy多进程")
    p.add_argument("--loader_workers", type=int, default=4)
    p.add_argument("--no_context_tie", action="store_true")
    p.add_argument("--visualize", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    log = print if rank == 0 else (lambda *a, **k: None)

    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    log(f"rank {rank}/{world_size}, 设备 {device}")

    set_seed(args.seed)  # 数据管道在各 rank 完全一致(同种子), DDP 只切分样本

    action_file = "action.csv" if args.full_data else "action_head.csv"
    t0 = time.time()
    df = load_actions(os.path.join(args.data_path, action_file))
    sessions = split_sessions(df, time_cut=args.time_cut, cut_type=args.cut_type)
    graph = build_graph(sessions, os.path.join(args.data_path, "jdata_product.csv"))
    walker = Node2VecWalker(graph, p=args.p, q=args.q, seed=args.seed, backend=args.walker_backend)
    walks = walker.generate(args.walks_per_node, args.walk_length, workers=args.walk_workers)
    centers, contexts = generate_pairs(walks, args.window_size)
    log(
        f"图 {graph.num_nodes} 节点/{graph.num_edges} 边, 样本对 {len(centers)}, "
        f"预处理耗时 {time.time()-t0:.1f}s"
    )

    trainer = EGESTrainer(
        graph,
        embedding_dim=args.embedding_dim,
        attention_hidden=args.attention_hidden,
        lr=args.lr,
        num_neg=args.num_neg,
        tie_context=not args.no_context_tie,
        seed=args.seed,
        device=device,
        distributed=distributed,
    )
    losses = trainer.fit(
        centers, contexts,
        epochs=args.epochs, batch_size=args.batch_size,
        num_workers=args.loader_workers, log=log,
    )

    if rank == 0:
        out = args.output_dir
        os.makedirs(out, exist_ok=True)
        trainer.save_checkpoint(os.path.join(out, "checkpoints", "model_final.pt"))
        emb = trainer.embed_all()
        att = trainer.attention_stats()
        paths = save_embeddings(
            graph.node_ids, emb, os.path.join(out, "embedding"),
            attention=att, feature_names=("item",) + tuple(graph.side_names),
        )
        log(f"平均注意力: {dict(zip(('item',) + tuple(graph.side_names), np.round(att, 4)))}")
        log(f"嵌入已保存: {paths['npz']}")
        plot_loss_curve(losses, out)
        if args.visualize:
            visualize_embeddings(
                graph.node_ids, emb,
                os.path.join(args.data_path, "jdata_product.csv"),
                os.path.join(out, "embedding", "plots"),
            )

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    log("完成 ✓")


if __name__ == "__main__":
    main()