"""node2vec 二阶带偏置随机游走, 两个后端:

- **pyg 后端** (默认优先, 可选): torch_cluster.random_walk, GPU 上执行,
  数万节点约 1s 内完成全部游走.
- **numpy 后端** (内置兜底): 纯 numpy 多进程实现, 无额外依赖.

两个后端的语义一致:
    pi(x | prev, cur) 正比于  w(cur, x) * a(x; prev)
    a = 1/p   若 x == prev        (走回头路)
    a = 1     若 x 与 prev 相邻
    a = 1/q   其他
    首步退化为按边权转移.

torch_cluster.random_walk 不支持边权, 这里用"多重边展开"的标准技巧:
权重为 w 的边展开成 w 条平行边(coalesced=False), 采样概率自然正比权重;
展开总量超过 max_unroll 时按比例整体缩放以控制内存.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import List

import numpy as np

from .data import ItemGraph

# fork 模式下子进程直接继承该全局变量, 避免大对象重复 pickle
_WALKER: "Node2VecWalker | None" = None


def _walk_chunk(args):
    starts, length, seed = args
    walker = _WALKER
    rng = np.random.default_rng(seed)
    return [walker.walk(int(s), length, rng) for s in starts]


def _try_import_torch_cluster():
    try:
        import torch_cluster  # noqa: F401
        return True
    except ImportError:
        return False


class Node2VecWalker:
    def __init__(
        self,
        graph: ItemGraph,
        p: float = 1.0,
        q: float = 1.0,
        seed: int = 42,
        backend: str = "auto",      # auto | pyg | numpy
        device: str | None = None, # pyg 后端使用的设备, None 表示自动
    ):
        self.g = graph
        self.p = float(p)
        self.q = float(q)
        self.seed = int(seed)

        if backend == "auto":
            backend = "pyg" if _try_import_torch_cluster() else "numpy"
        if backend not in ("pyg", "numpy"):
            raise ValueError(f"未知 backend: {backend}")
        if backend == "pyg" and not _try_import_torch_cluster():
            raise RuntimeError("backend=pyg 需要 pip install torch_cluster")
        self.backend = backend
        self.device = device

        self._adj_sets: List[set] = [set(n.tolist()) for n in graph.neighbors]
        self._prob_cache: dict = {}

    # ------------------------------------------------------------ 多重边展开
    def _build_multi_edges(self, max_unroll: int = 10_000_000):
        """把带权邻接表展开成 (row, col) 多重边数组, 供 torch_cluster 使用."""
        g = self.g
        src_parts, dst_parts = [], []
        total_weight = 0.0
        for u in range(g.num_nodes):
            nbrs = g.neighbors[u]
            ws = g.weights[u]
            if len(nbrs) == 0:
                continue
            total_weight += float(ws.sum())
        # 超限时整体缩放, 保证每条边至少保留 1 次
        scale = 1.0 if total_weight <= max_unroll else max_unroll / total_weight
        for u in range(g.num_nodes):
            nbrs = g.neighbors[u]
            ws = g.weights[u]
            if len(nbrs) == 0:
                continue
            counts = np.maximum(1, np.rint(ws * scale)).astype(np.int64)
            src_parts.append(np.repeat(np.int64(u), counts.sum()))
            dst_parts.append(np.repeat(nbrs, counts))
        if not src_parts:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        return np.concatenate(src_parts), np.concatenate(dst_parts)

    # ------------------------------------------------------------ pyg 后端
    def _generate_pyg(self, num_walks: int, walk_length: int) -> np.ndarray:
        import torch
        import torch_cluster

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(self.device)

        row_np, col_np = self._build_multi_edges()
        row = torch.from_numpy(row_np).to(dev)
        col = torch.from_numpy(col_np).to(dev)

        starts = torch.arange(self.g.num_nodes, device=dev).repeat_interleave(num_walks)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        perm = torch.randperm(starts.numel(), generator=g).to(dev)
        starts = starts[perm]

        torch.manual_seed(self.seed)  # 游走内核用全局 RNG
        out = torch_cluster.random_walk(
            row, col, starts, walk_length=walk_length - 1,
            p=self.p, q=self.q, coalesced=False,
            num_nodes=self.g.num_nodes,
        )
        # 输出 [N, walk_length](含起点), 与 numpy 后端格式对齐; 卡死节点
        # (不存在于本图) 产生的自环对会被 generate_pairs 的 a != b 过滤掉
        walks = out[:, :walk_length].contiguous()
        return walks.cpu().numpy().astype(np.int64)

    # ------------------------------------------------------------ numpy 后端
    def _first_probs(self, cur: int):
        w = self.g.weights[cur]
        s = w.sum()
        if s <= 0:
            return None
        return w / s

    def _transition_probs(self, prev: int, cur: int) -> np.ndarray:
        key = (prev, cur)
        cached = self._prob_cache.get(key)
        if cached is not None:
            return cached

        nbrs = self.g.neighbors[cur]
        w = self.g.weights[cur]
        prev_set = self._adj_sets[prev]
        alpha = np.empty(len(nbrs))
        for k, x in enumerate(nbrs):
            if x == prev:
                alpha[k] = 1.0 / self.p
            elif int(x) in prev_set:
                alpha[k] = 1.0
            else:
                alpha[k] = 1.0 / self.q
        probs = w * alpha
        s = probs.sum()
        if s <= 0:
            probs = np.full(len(nbrs), 1.0 / len(nbrs))
        else:
            probs = probs / s
        if len(self._prob_cache) < 2_000_000:
            self._prob_cache[key] = probs
        return probs

    def walk(self, start: int, length: int, rng: np.random.Generator) -> np.ndarray:
        """单次游走(numpy 后端用), 返回包含起点的路径."""
        g = self.g
        if length <= 1 or g.degrees[start] == 0:
            return np.array([start], dtype=np.int64)

        path = [int(start)]
        prev = cur = int(start)
        uniform = self.p == 1.0 and self.q == 1.0
        for step in range(length - 1):
            if g.degrees[cur] == 0:
                break
            probs = self._first_probs(cur) if (step == 0 or uniform) else self._transition_probs(prev, cur)
            if probs is None:
                break
            nxt = int(rng.choice(g.neighbors[cur], p=probs))
            path.append(nxt)
            prev, cur = cur, nxt
        return np.array(path, dtype=np.int64)

    def _generate_numpy(self, num_walks: int, walk_length: int, workers: int | None) -> np.ndarray:
        global _WALKER
        _WALKER = self

        V = self.g.num_nodes
        starts = np.tile(np.arange(V), num_walks)
        rng = np.random.default_rng(self.seed)
        rng.shuffle(starts)

        if workers is None:
            workers = min(mp.cpu_count(), 32)
        if mp.get_start_method(allow_none=True) != "fork":
            workers = 1  # spawn 平台没有继承的全局变量, 退化为单进程

        n_chunks = max(1, workers * 4)
        chunks = np.array_split(starts, n_chunks)
        args = [(chunk, walk_length, self.seed + i) for i, chunk in enumerate(chunks)]

        if workers > 1:
            with mp.Pool(workers) as pool:
                results = pool.map(_walk_chunk, args)
        else:
            results = [_walk_chunk(a) for a in args]

        walks = np.full((len(starts), walk_length), -1, dtype=np.int64)
        i = 0
        for res in results:
            for path in res:
                walks[i, : len(path)] = path
                i += 1
        return walks

    # ---------------------------------------------------------------- API
    def generate(
        self,
        num_walks: int,
        walk_length: int,
        workers: int | None = None,
    ) -> np.ndarray:
        """每个节点做 num_walks 次长度 walk_length 的游走(含起点).

        返回 [num_walks*V, walk_length] 矩阵; numpy 后端提前结束的游走以 -1 填充.
        """
        if self.backend == "pyg":
            return self._generate_pyg(num_walks, walk_length)
        return self._generate_numpy(num_walks, walk_length, workers)