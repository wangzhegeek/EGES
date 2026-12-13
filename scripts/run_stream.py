"""流式(按时间窗口增量)EGES 训练入口.

用法:
    python scripts/run_stream.py --data_path data/ --output_dir output/stream \
        --time_interval 24 --epochs 1
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from eges.data import load_actions
from eges.stream import StreamingEGES
from eges.utils import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="EGES 流式训练")
    p.add_argument("--data_path", type=str, default="data/")
    p.add_argument("--output_dir", type=str, default="output/stream/")
    p.add_argument("--full_data", action="store_true")
    p.add_argument("--time_interval", type=float, default=1.0, help="时间窗口大小(小时)")
    p.add_argument("--save_interval", type=int, default=10, help="每 N 个窗口保存一次")
    p.add_argument("--embedding_dim", type=int, default=128)
    p.add_argument("--attention_hidden", type=int, default=64)
    p.add_argument("--walk_length", type=int, default=10)
    p.add_argument("--window_size", type=int, default=5)
    p.add_argument("--walks_per_node", type=int, default=10)
    p.add_argument("--p", type=float, default=0.25)
    p.add_argument("--q", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_neg", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=1, help="每窗口训练轮数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0, help="-1 表示 CPU")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}") if (args.gpu >= 0 and torch.cuda.is_available()) else torch.device("cpu")
    print(f"设备: {device}")

    action_file = "action.csv" if args.full_data else "action_head.csv"
    df = load_actions(os.path.join(args.data_path, action_file))

    streamer = StreamingEGES(
        data_path=args.data_path,
        output_dir=args.output_dir,
        products_csv=os.path.join(args.data_path, "jdata_product.csv"),
        time_interval_hours=args.time_interval,
        save_interval=args.save_interval,
        embedding_dim=args.embedding_dim,
        attention_hidden=args.attention_hidden,
        walk_length=args.walk_length,
        window_size=args.window_size,
        walks_per_node=args.walks_per_node,
        p=args.p,
        q=args.q,
        lr=args.lr,
        num_neg=args.num_neg,
        batch_size=args.batch_size,
        epochs_per_window=args.epochs,
        seed=args.seed,
        device=device,
    )
    losses = streamer.run(df)
    print(f"流式训练完成, 共 {streamer.window_count} 个窗口, 平均损失 {sum(losses)/max(len(losses),1):.4f}")


if __name__ == "__main__":
    main()