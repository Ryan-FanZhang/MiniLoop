# MiniLoop

[English](README.md) | 中文

从零训练一个小型 **Loop Transformer（循环 Transformer）** 语言模型，单张消费级 GPU 或免费的 Google Colab 即可跑通预训练 → SFT → 对话。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/MiniLoop/blob/main/miniloop_colab.ipynb)

## 什么是 Loop Transformer

普通 Transformer：`N` 层，每层参数都不同。
Loop Transformer：只有 `N` 层参数，但前向时把这 `N` 层当成一个共享块**重复执行 `num_loops` 次**：

```
embedding ──► [layer_1 … layer_N] ──► [layer_1 … layer_N] ──► … ──► norm ──► lm_head
              \___ loop t = 0 ___/     \___ loop t = 1 ___/
                       ▲                        ▲
               + loop_embed[0]     + loop_embed[1] + embedding（input injection）
```

- **参数量 ≈ N 层**，**有效深度 = N × num_loops**，用计算换参数。
- `loop_embed`：每次循环加一个可学习向量，让共享层知道“现在是第几轮”。
- `loop_inject`（默认开启）：从第 2 轮起把原始 token embedding 重新加回隐藏状态，防止深层循环遗忘输入。
- KV cache 按「循环步 × 层」分别存储，`generate()` 照常可用。
- `num_loops=1` 时与普通 Transformer 完全等价。

实现见 [model/model_miniloop.py](model/model_miniloop.py) 中的 `MiniLoopModel`。

## 快速开始

### 1. 安装

```bash
git clone https://github.com/Ryan-FanZhang/MiniLoop.git
cd MiniLoop
pip install -r requirements.txt   # 另需自行安装 torch
```

### 2. 数据

数据集格式与 MiniMind 相同，可从 HuggingFace 下载：
[`jingyaogong/minimind_dataset`](https://huggingface.co/datasets/jingyaogong/minimind_dataset)，放到 `./dataset/`：

- `pretrain_t2t_mini.jsonl`（1.2GB）：预训练
- `sft_t2t_mini.jsonl`（1.6GB）：SFT

```bash
huggingface-cli download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl --repo-type dataset --local-dir dataset
```

### 3. 训练

```bash
cd trainer
# 预训练：4 层 × 循环 2 次（有效深度 8）
python train_pretrain.py --hidden_size 768 --num_hidden_layers 4 --num_loops 2
# SFT
python train_full_sft.py --hidden_size 768 --num_hidden_layers 4 --num_loops 2
```

权重保存为 `out/{pretrain|full_sft}_{hidden_size}_loop{num_loops}.pth`（`num_loops=1` 时没有 `_loop` 后缀），不会与普通模型的权重互相覆盖。

12GB 显存的显卡建议使用 `--batch_size 16 --accumulation_steps 16`（等效 batch 与默认相同）。

### 4. 对话测试

```bash
python eval_llm.py --weight full_sft --hidden_size 768 --num_hidden_layers 4 --num_loops 2
```

## 主要参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--num_hidden_layers` | 8 | 共享块中的**唯一**层数 |
| `--num_loops` | 1 | 共享块重复次数，1 = 普通 Transformer |
| `--loop_inject` | 1 | 每轮是否重新注入输入 embedding |
| `--use_moe` | 0 | 可与循环同时使用 |

显存与速度大致随 `num_hidden_layers × num_loops` 线性增长；参数量只随 `num_hidden_layers` 增长。

| 配置 | 参数量 | 计算量（相对 64M 普通模型） |
|---|---|---|
| 8 层，不循环 | 约 64M | 1× |
| 4 层 × 2 轮 | 约 34M | 1× |
| 8 层 × 2 轮 | 约 64M | 2× |

所有训练脚本（pretrain / full_sft / lora / dpo / ppo / grpo / agent）以及 `scripts/serve_openai_api.py`、`scripts/eval_toolcall.py` 都支持 `--num_loops` 和 `--loop_inject`。

## Google Colab

打开 [miniloop_colab.ipynb](miniloop_colab.ipynb)，选择 GPU 运行时（T4 即可），从上到下运行。默认只用数据的一个子集，以便在免费额度内跑完。

## 致谢与许可

本项目基于 [MiniMind](https://github.com/jingyaogong/minimind)（Apache-2.0）修改而来，详见 [NOTICE](NOTICE)。本项目同样以 Apache-2.0 许可发布。
