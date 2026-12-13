# EGES (Enhanced Graph Embedding with Side Information) — v2 重构版

按 KDD'18 论文《Billion-scale Commodity Embedding for E-commerce Recommendation in Alibaba》正确实现的 EGES，纯 PyTorch（**不再依赖 torch_geometric / torch-cluster**）。

## v2 修复的核心问题

旧实现（已归档至 `legacy/`）存在以下致命 bug：

| 问题 | 旧代码行为 | v2 行为 |
|------|------------|---------|
| 注意力输入错误 | `MLP(arange(F))` 用常量算注意力 → 所有商品共享同一组权重 | `a_v = softmax(MLP(concat(h_v^0..h_v^S)))`，按论文用商品自身嵌入拼接，**逐商品个性化** |
| 侧信息未参与训练 | GPU 版只训 Node2Vec，侧信息嵌入从未收到梯度，导出时直接注入噪声 | 融合表示 `H_v = Σ a_j h_j` 端到端参与 SGNS 训练 |
| 融合方式错误 | `node2vec_emb + feature_emb` 简单相加 | 论文的注意力加权求和（含商品自身嵌入 h⁰） |
| ID 空间混用 | 原始 sku_id 直接索引内部节点表，靠 clamp 兜底 | 严格区分原始 ID 与内部索引，全程无 clamp |
| 侧信息大 ID 直接查表 | `brand=9167` 查 `Embedding(len(set)+1)` 越界后 clamp 吞掉 | 全部重索引为 1..K，**0 号位保留给 UNK** |
| 游走不是 node2vec | native 版 p/q 参数被忽略（均匀游走）；GPU 版依赖未安装的 torch-cluster | 双后端：`torch_cluster` GPU 游走（默认，约 1s）+ 纯 numpy 多进程兜底，正确支持 p/q 与边权 |
| 流式训练失效 | 图增长后 state_dict 尺寸不匹配报错被 except 吞掉，每窗口都从零开始 | 增长表 + 显式拷贝旧节点权重，**真·热启动** |
| 多卡不是真分布式 | 各进程独立训练 + 每 epoch 手动平均参数 | 标准 DDP（torchrun），DistributedSampler 切分样本、梯度自动同步 |
| 其他 | BOM 头文件读不了、`np.save(dict)`、无效样本用默认值顶替、`--sync_gradients` 参数不存在 | `encoding='utf-8-sig'`、`np.savez` 结构化保存、无效样本在建图阶段剔除 |

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
cd EGES
```

**单机训练：**

```bash
python scripts/run_single.py \
    --data_path data/ --output_dir output/single \
    --epochs 5 --embedding_dim 128 --gpu 0 --visualize
```

**多 GPU（标准 DDP，梯度同步）：**

```bash
torchrun --nproc_per_node=2 scripts/run_ddp.py \
    --data_path data/ --output_dir output/ddp --epochs 5
```

**流式增量训练：**

```bash
python scripts/run_stream.py \
    --data_path data/ --output_dir output/stream \
    --time_interval 24 --save_interval 10 --epochs 1
```

## 数据格式

- `action_head.csv`（或 `--full_data` 用 `action.csv`）：`user_id, sku_id, action_time, module_id, type`
- `jdata_product.csv`：`sku_id, brand, shop_id, cate, market_time`（**带 BOM 头，已按 utf-8-sig 处理**）

会话切分规则：行为类型为 `cut_type`(默认2) 或与下一条行为间隔超过 `time_cut`(默认30分钟) 时切分。

## 模型结构

```
H_v = Σ_j a_v[j] · h_v^(j),  a_v = softmax( MLP( [h_v^(0); h_v^(1); ...; h_v^(S)] ) )
      ├── h^(0): 商品自身嵌入        └─ MLP: 2 层 Tanh→Softmax，逐商品个性化权重
      ├── h^(1..S): cate / brand / shop 嵌入（0=UNK）
      └─ 训练目标: 带负采样的 skip-gram（unigram^0.75 负采样表）
```

## 随机游走后端

`--walker_backend` 可选：

- **`pyg`（默认 auto 优先）**：`torch_cluster.random_walk`，GPU 执行，数万节点约 1 秒完成；边权通过"多重边展开"实现（权重 w 的边 → w 条平行边），展开量超过 1000 万条时自动整体缩放
- **`numpy`**：纯 numpy 多进程（96 核机器表现良好），无额外依赖，语义与 pyg 后端一致（同样的 p/q 二阶偏置公式）

## 输出

```
output/<run>/
├── checkpoints/model_final.pt    # 模型 + 节点表 + 侧信息词表
├── embedding/
│   ├── node_embeddings.npz       # node_ids / embeddings / mean_attention / feature_names
│   ├── node_embeddings.txt       # 每行一个商品向量（与旧格式兼容）
│   └── plots/                    # t-SNE 按 cate/brand/shop 上色（--visualize）
└── loss_curve.png
```

下游加载：

```python
from eges.utils import load_embeddings
node_ids, embeddings = load_embeddings("output/single/embedding/node_embeddings.npz")
```

## 与旧代码的关系

旧实现（`legacy/`）保留供对照参考，不再维护。v2 把"数据管道 / 游走 / 模型 / 训练 / 流式"拆成职责单一的模块，全程无静默 clamp 兜底、异常直接抛出而非吞掉、完整类型注解。

## 引用

```bibtex
@inproceedings{wang2018billion,
  title={Billion-scale commodity embedding for e-commerce recommendation in alibaba},
  author={Wang, Jizhe and Huang, Pipei and Zhao, Huan and Zhang, Zhibo and Zhao, Binqiang and Lee, Dik Lun},
  booktitle={Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages={839--848},
  year={2018}
}
```