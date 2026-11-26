# MiniLoop

English | [中文](README_zh.md)

Train a small **Loop Transformer** (looped / recurrent-depth Transformer) language model from scratch. A single consumer GPU or a free Google Colab runtime is enough to go through pretraining → SFT → chat.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/MiniLoop/blob/main/miniloop_colab.ipynb)

## What is a Loop Transformer

A regular Transformer has `N` layers, each with its own parameters.
A Loop Transformer has only `N` layers of parameters, but runs them as a shared block **`num_loops` times** in the forward pass:

```
embedding ──► [layer_1 … layer_N] ──► [layer_1 … layer_N] ──► … ──► norm ──► lm_head
              \___ loop t = 0 ___/     \___ loop t = 1 ___/
                       ▲                        ▲
               + loop_embed[0]     + loop_embed[1] + embedding (input injection)
```

- **Parameters ≈ N layers**, **effective depth = N × num_loops**: compute is traded for parameters.
- `loop_embed`: a learnable vector added at each loop so the shared layers know which iteration they are in.
- `loop_inject` (on by default): from the 2nd loop on, the original token embeddings are added back to the hidden state so deep loops do not forget the input.
- The KV cache is kept per (loop step, layer), so `generate()` works as usual.
- With `num_loops=1` the model is exactly a plain Transformer.

See `MiniLoopModel` in [model/model_miniloop.py](model/model_miniloop.py).

## Quick start

### 1. Install

```bash
git clone https://github.com/Ryan-FanZhang/MiniLoop.git
cd MiniLoop
pip install -r requirements.txt   # install torch separately
```

### 2. Data

The data format is the same as MiniMind's. Download from HuggingFace
[`jingyaogong/minimind_dataset`](https://huggingface.co/datasets/jingyaogong/minimind_dataset) into `./dataset/`:

- `pretrain_t2t_mini.jsonl` (1.2 GB): pretraining
- `sft_t2t_mini.jsonl` (1.6 GB): SFT

```bash
huggingface-cli download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl --repo-type dataset --local-dir dataset
```

### 3. Train

```bash
cd trainer
# pretraining: 4 layers x 2 loops (effective depth 8)
python train_pretrain.py --hidden_size 768 --num_hidden_layers 4 --num_loops 2
# SFT
python train_full_sft.py --hidden_size 768 --num_hidden_layers 4 --num_loops 2
```

Weights are saved as `out/{pretrain|full_sft}_{hidden_size}_loop{num_loops}.pth` (no `_loop` suffix when `num_loops=1`), so they never overwrite plain-model weights.

On a 12 GB GPU use `--batch_size 16 --accumulation_steps 16` (same effective batch as the defaults).

### 4. Chat

```bash
python eval_llm.py --weight full_sft --hidden_size 768 --num_hidden_layers 4 --num_loops 2
```

## Key arguments

| Argument | Default | Description |
|---|---|---|
| `--num_hidden_layers` | 8 | number of **unique** layers in the shared block |
| `--num_loops` | 1 | how many times the block is repeated; 1 = plain Transformer |
| `--loop_inject` | 1 | re-inject input embeddings on every loop |
| `--use_moe` | 0 | can be combined with looping |

Memory and time grow roughly linearly with `num_hidden_layers × num_loops`; the parameter count grows only with `num_hidden_layers`.

| Config | Params | Compute (vs. 64M plain) |
|---|---|---|
| 8 layers, no loop | ~64M | 1× |
| 4 layers × 2 loops | ~34M | 1× |
| 8 layers × 2 loops | ~64M | 2× |

All training scripts (pretrain / full_sft / lora / dpo / ppo / grpo / agent) plus `scripts/serve_openai_api.py` and `scripts/eval_toolcall.py` accept `--num_loops` and `--loop_inject`.

## Google Colab

Open [miniloop_colab.ipynb](miniloop_colab.ipynb), choose a GPU runtime (T4 is fine) and run all cells. By default it uses a subset of the data so it finishes within the free quota.

## Acknowledgements & license

This project is derived from [MiniMind](https://github.com/jingyaogong/minimind) (Apache-2.0); see [NOTICE](NOTICE). MiniLoop is also released under Apache-2.0.
