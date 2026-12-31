# llm-architecture

在相同训练预算下比较语言模型架构。当前实验包括 HySparse2 的四路 mHC、Loom、GR 和 Qwen3.8 风格的混合注意力加 mHC。各组使用同一份分词结果、文档顺序和验证集。

各架构的设计与实验记录按目录整理，见 [HySparse2](docs/HySparse2/README.md)、[HySparse2-Loom](docs/HySparse2-Loom/README.md) 和 [Qwen3.8-mHC](docs/Qwen3.8-mHC/README.md)。

## 用 uv 准备环境

在仓库根目录运行以下命令。项目使用 Python 3.12，依赖版本由 `uv.lock` 固定。数据处理只需要 CPU。

```bash
uv sync --locked
uv run --locked python scripts/prepare_data.py --help
```

## Qwen3.8-mHC 305M

[Qwen3_8-mHC](Qwen3_8-mHC/) 按 [Qwen3.8-27B 稠密文本结构](https://huggingface.co/Qwen/Qwen3.8-27B#model-overview) 缩放到 305,377,862 个参数。从头训练，沿用 SmolLM2 的 49,152 词表、共享嵌入和项目优化器。5 组各含 3 层 Gated DeltaNet 和 1 层门控全注意力，每层都有 SwiGLU。默认使用四路完整 mHC，20 轮 Sinkhorn。可用 `--residual-mode mhc_identity` 切换到原 HySparse2 的单位阵跳连，此时参数量会降低。

CPU 小模型使用逐 token 递推。CUDA BF16 训练使用 [FLA](https://github.com/fla-org/flash-linear-attention) 的分块 Gated Delta Rule，需启用 `gdn` 可选依赖。下列八卡命令使用既有预处理数据和完整一轮的 WSD 计划，停在第 2,000 步。

```bash
uv run --locked --extra cpu pytest -q tests/test_qwen38.py
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
uv sync --locked --inexact --extra cu126 --extra gdn
uv run --no-sync pytest -q tests/test_qwen38.py
RUN="runs/qwen38-mhc-305m-$(date +%Y%m%d-%H%M%S)"
uv run --no-sync torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --architecture qwen3.8-mhc --residual-mode mhc --device cuda --precision bf16 \
  --data-dir "$DATA_DIR/processed/smollm2" --output-dir "$RUN/train" \
  --seed 42 --seq-len 2048 --batch-size 4 --grad-accum 3 --stop-after 2000 \
  --lr 0.001 --grad-clip 1.0 --log-every 1 --eval-every 100 --eval-batches 3 --save-every 100
```

使用 `--adapter qwen3.8-mhc` 加载检查点。支持 PPL、对数似然与普通增量生成。GDN 缓存由卷积历史和递推状态组成，全注意力层缓存各自的 K/V。HySparse2 专用的锚点 Top-K 指标和静态解码图不适用于此模型。

## Qwen3.8-KDA-mHC 305M

查看[八卡训练、完整验证集 PPL 与多键值检索对照](docs/Qwen3.8-KDA-mHC/README.md)。

[KDA 实现](Qwen3_8-mHC/kda.py) 仅替换原版的 15 个线性注意力模块。按 [Kimi Linear 第 3、4 节](https://arxiv.org/abs/2510.26692) 使用逐键通道衰减、每值头一个写入系数、低秩 Sigmoid 输出门。遗忘门秩 128，输出门秩 416，保持 FFN 尺寸及全注意力层不变。总计 305,318,207 个参数。训练与多 token 预填充使用 FLA 分块算子，CPU 和单 token 解码使用 FP32 状态递推。沿用上节的 uv 环境、`gdn` 依赖与数据。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
uv sync --locked --inexact --extra cu126 --extra gdn
uv run --no-sync pytest -qs tests/test_kda.py
RUN="runs/qwen38-kda-mhc-305m-$(date +%Y%m%d-%H%M%S)"
uv run --no-sync torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --architecture qwen3.8-kda-mhc --residual-mode mhc --device cuda --precision bf16 \
  --data-dir "$DATA_DIR/processed/smollm2" --output-dir "$RUN/train" \
  --seed 42 --seq-len 2048 --batch-size 4 --grad-accum 3 --stop-after 2000 \
  --lr 0.001 --grad-clip 1.0 --log-every 1 --eval-every 100 --eval-batches 3 --save-every 100
uv run --no-sync torchrun --standalone --nproc-per-node=8 scripts/evaluate.py \
  --adapter qwen3.8-kda-mhc --device cuda --precision bf16 --batch-size 4 \
  --checkpoint "$RUN/train/latest.pt" --data-dir "$DATA_DIR/processed/smollm2" \
  --output-dir "$RUN/ppl"
```

用原版和 Integral 版本同一步数的运行目录作为 `BASE` 和 `INTEGRAL`。比较训练日志时检查数据清单、共享配置、学习率、步数、累计目标数及每卡显存。多键值检索使用[已准备的 RULER 数据](#准备评测数据)。运行 Integral 评测时需先按下节设置官方算子的 `PYTHONPATH`。

```bash
uv run --no-sync python Qwen3_8-mHC/compare_integral.py --steps 2000 \
  --baseline "$BASE/train" --integral "$INTEGRAL/train" --kda "$RUN/train" \
  --output-dir "$RUN/comparison"
RULER="$DATA_DIR/benchmarks/hysparse2-v1/ruler"
for version in baseline integral kda; do
  case "$version" in
    baseline) adapter=qwen3.8-mhc; source_run="$BASE" ;;
    integral) adapter=qwen3.8-integral-mhc; source_run="$INTEGRAL" ;;
    kda) adapter=qwen3.8-kda-mhc; source_run="$RUN" ;;
  esac
  common=(--adapter "$adapter" --device cuda --precision bf16
          --checkpoint "$source_run/train/latest.pt" --data-dir "$RULER")
  uv run --no-sync torchrun --standalone --nproc-per-node=8 scripts/evaluate_ruler.py \
    "${common[@]}" --batch-size 8 --max-gap 32 --output-dir "$RUN/ruler-$version" \
    --tasks niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery
  uv run --no-sync python scripts/analyze_ruler.py --data-dir "$RULER" \
    --run-dir "$RUN/ruler-$version" > "$RUN/ruler-$version/analysis.json"
  uv run --no-sync torchrun --standalone --nproc-per-node=8 scripts/probe_key_binding.py \
    "${common[@]}" --batch-size 4 --pairs 100 --seed 42 --output-dir "$RUN/binding-$version"
done
```

`evaluate_ruler.py --tasks` 只对选定任务做等权平均，省略参数时仍跑完整 RULER。另用[配对测试](scripts/probe_key_binding.py)评估同一正文中只更换查询键的效果。文中包含 16 条同格式数字事实，目标数 N 在 2–6 之间均衡分配。对每个候选七位数计算条件对数似然之和，统计前 N 名对目标与另一组目标的召回率。配对准确率比较正确配对与交换配对的平均对数似然，平局计半。此项提供候选集合，独立于 RULER 自由生成分数。

## Qwen3.8-Integral-mHC 314M

[八卡 2,000 步对照报告](docs/Qwen3.8-Integral-mHC/README.md) 包含训练曲线、完整验证集及分领域 PPL、四种上下文长度下的慢状态读出消融。

[积分读出](Qwen3_8-mHC/integral.py) 将 [Integral DeltaNet 论文](https://arxiv.org/abs/2611.32063) 式 6、7 应用于上述 15 个 GDN 层。保留原有按头衰减、分组 Q/K、FFN 和全注意力。每个值头新增一个 FP32 慢状态和两组独立的逐通道门，秩 128，初始时间尺度 1,024。共享权重按原顺序初始化，总参数量 313,768,262。CUDA BF16 训练对线性注意力模块做激活重计算。

使用上节的 uv 环境和 `gdn` 依赖。[官方代码](https://github.com/junsoo424/Integral-DeltaNet/tree/f6ec94e15d7b4a3eaea5d8b888168a2e1a7b7ac9) 没有 Python 打包配置，单独检出固定版本，使用其分块读出与扫描算子。每个新终端都需要设置 `PYTHONPATH`，包括使用 `--adapter qwen3.8-integral-mhc` 评测时。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
IDN="$PWD/runs/deps/Integral-DeltaNet-f6ec94e"
test -d "$IDN/.git" || git clone https://github.com/junsoo424/Integral-DeltaNet.git "$IDN"
git -C "$IDN" checkout --detach f6ec94e15d7b4a3eaea5d8b888168a2e1a7b7ac9
export PYTHONPATH="$IDN${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync pytest -qs tests/test_integral.py
RUN="runs/qwen38-integral-mhc-314m-$(date +%Y%m%d-%H%M%S)"
uv run --no-sync torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --architecture qwen3.8-integral-mhc --residual-mode mhc --device cuda --precision bf16 \
  --data-dir "$DATA_DIR/processed/smollm2" --output-dir "$RUN/train" \
  --seed 42 --seq-len 2048 --batch-size 4 --grad-accum 3 --stop-after 2000 \
  --lr 0.001 --grad-clip 1.0 --log-every 1 --eval-every 100 --eval-batches 3 --save-every 100
```

用相同步数的原版日志进行对比，`BASE` 指向原版运行目录。第二条命令在同一检查点上对比正常读出与只读快状态的验证 Loss，统计逐层慢状态读出权重与积分率。仅推理时更改读出门，使用相同内核，保留检查点不变。每卡每批的 8,192 个预测目标保持原顺序，按指定长度重新分段。结果用于检查可见上下文长度对 Loss 的影响。

```bash
uv run --no-sync python Qwen3_8-mHC/compare_integral.py --steps 2000 \
  --baseline "$BASE/train" --integral "$RUN/train" --output-dir "$RUN/comparison"
uv run --no-sync torchrun --standalone --nproc-per-node=8 Qwen3_8-mHC/probe_integral.py \
  --baseline-checkpoint "$BASE/train/latest.pt" --lengths 2048 512 4096 8192 \
  --checkpoint "$RUN/train/latest.pt" --data-dir "$DATA_DIR/processed/smollm2" \
  --output "$RUN/probe.json"
```

## HySparse2 稠密模型

[模型实现](HySparse2/)提供约 3.05 亿参数的默认配置和约 791 万参数的 `tiny` 配置。两者默认使用 4 路 mHC，按 HySparse2 论文固定残差混合矩阵为单位阵。两者共用 SmolLM2 的 49,152 词表，输入嵌入与输出头共享权重。[架构与实现取舍](docs/HySparse2/hysparse2.md)记录了层布局、mHC、分块选点和缓存语义。

查看结构时仅在 PyTorch 的 `meta` 设备上建立模块，不分配完整权重。数据预处理本身无需安装 PyTorch。

```bash
uv run --locked --extra cpu python -m HySparse2
uv run --locked --extra cpu python -m HySparse2 --tiny --verbose
uv run --locked --extra cpu python -m HySparse2 --residual-mode mhc
```

可用 `HySparse2Config(residual_mode="mhc")` 启用完整 mHC，默认执行 20 轮 Sinkhorn 归一化。设为 `"standard"` 可切回单路普通残差，设为 `"mhc_identity"` 恢复默认配置。

用小模型跑一次前向、反向传播和增量解码。换用默认模型时，测试长度要超过 1,152 才会实际淘汰历史位置。

```bash
uv run --locked --extra cpu python - <<'PY'
import torch
from HySparse2 import HySparse2Config, HySparse2ForCausalLM

cfg = HySparse2Config.tiny()
model = HySparse2ForCausalLM(cfg)
ids = torch.randint(cfg.vocab_size, (1, 64))
result = model(ids, labels=ids)
result.loss.backward()
print(result.logits.shape, result.loss.item())

model.eval()
with torch.inference_mode():
    prefix = model.prefill(ids[:, :-1])
    step = model(ids[:, -1:], cache=prefix, use_cache=True)
    print(step.logits.shape, step.cache.length)
PY
```

输入为等长的 `[batch, time]` 整数 ID。读取下方的 uint16 文件时，用 `torch.tensor(tokens[start:stop], dtype=torch.long)` 转换。传入未移位的 `labels`，模型内部执行下一词预测的移位，目标值 `-100` 不计入损失。EOS 作为普通输入 token，当前实现允许跨文档注意力。

CPU 和 CUDA 12.6 版 PyTorch 分别由 `--extra cpu` 和 `--extra cu126` 选择，两者互斥。在训练机上使用 `UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" uv sync --locked --extra cu126` 准备独立 GPU 环境。使用时保留对应的 `--extra` 参数，并显式将模型和输入移到 CUDA 设备。

## 处理预训练数据

将 `DATA_DIR` 设为原始数据的根目录。服务器上的实际目录见本地 `.env` 的训练数据文件夹一行。该文件包含 SSH 命令，切勿直接执行或 `source`。

| 数据源 | 相对 DATA_DIR 的文件路径 | 文本字段 | 训练 token 占比 |
|---|---|---|---:|
| FineWeb-Edu | `fineweb-edu/sample/10BT/*.parquet` | `text` | 75% |
| FineMath-4+ | `finemath/finemath-4plus/*.parquet` | `text` | 10% |
| CodeParrot-Clean | `codeparrot-clean/*.json.gz` 或 `*.jsonl.gz` | `content` | 15% |

也可用 `--fineweb-dir`、`--finemath-dir` 和 `--codeparrot-dir` 分别指定直接存放分片的目录。原始分片需事先下载，JSON 压缩包中每行应为一个对象。

```bash
# 示例路径，按本机或训练服务器上的位置设置
export DATA_DIR="$PWD/data"

# 小样本检查。按文件名顺序，每种来源取前 1000 行
uv run --locked python scripts/prepare_data.py --data-dir "$DATA_DIR" --max-docs-per-source 1000

# 全量处理，自动计算在不重复采样的条件下能达到的最大训练量
uv run --locked python scripts/prepare_data.py --data-dir "$DATA_DIR"

# 可选。复用全量分词缓存，制作固定为 10 亿训练 token 的实验集
uv run --locked python scripts/prepare_data.py --data-dir "$DATA_DIR" \
  --train-tokens 1000000000 --output-dir "$DATA_DIR/processed/experiment-1b"
```

首次运行会从 Hugging Face 下载固定版本的 [SmolLM2-1.7B 分词器](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71)，只需要 `tokenizer.json`。离线时用 `--tokenizer-json /path/to/tokenizer.json` 指向同版本文件。脚本校验 SHA-256、词表大小 49,152 和 EOS ID 0。

### 配比、划分与重跑

- 按文档流式读取，保留代码缩进和换行，跳过空值与纯空白。正文里的特殊标记按普通文本编码。每篇末尾追加一个 EOS，计入预算，不另加 BOS。
- 默认 `--seed 42 --val-fraction 0.01`。根据原文哈希划分，约 1% 的文档留作验证。完全相同的文本跨来源也分到同一侧。验证集保留全部留出文档，实际占比见清单。
- 训练集按种子打乱分片顺序和每个分片内的局部文档顺序，然后按各来源已完成的 token 比例交错写入。比例按全训练集计算，单个 batch 可能不同。每个来源的最后一篇可截短并保留 EOS，以满足精确配额。
- `--train-tokens` 必须是 20 的正整数倍，超出可用量时会提示各来源余量和最大预算。该参数控制混合量，仍需对输入分片分词。想快速试跑请用 `--max-docs-per-source`。
- 默认每批 128 篇。可用 `--batch-size` 调整内存占用，用环境变量 `RAYON_NUM_THREADS` 限制分词线程数。
- 中断后原命令重跑。输出目录旁的 `.token-cache/` 保存已完成分片，复用前校验文件摘要。全量模式对输入做 SHA-256，预览模式仅检查文件名、大小和修改时间。更改训练预算时，指定同一父目录下的新输出目录即可复用分词缓存。
- 已有成品会校验后复用，配置或输入不同则拒绝覆盖。磁盘需要同时容纳分词缓存和成品，每份每十亿 token 约 2 GB，另计索引和原始数据。

### 输出与读取

默认全量目录为 `$DATA_DIR/processed/smollm2/`，预览目录为 `$DATA_DIR/processed/preview-1000/`。可用 `--output-dir` 覆盖。

| 文件 | 内容 |
|---|---|
| `train.bin`、`val.bin` | 连续的小端 uint16 token ID，不做 padding，不绑定上下文长度 |
| `train.idx`、`val.idx` | 小端 uint64 文档边界，以 token 为单位，从 0 开始，最后一项为总 token 数 |
| `train.src`、`val.src` | 每篇一个 uint8 来源编号，0 为 FineWeb，1 为 FineMath，2 为 CodeParrot |
| `manifest.json` | 分词器版本、输入标识、划分参数、各来源实际用量、截断情况与成品 SHA-256 |

用 NumPy 读取第一篇训练文档，返回的序列包含结尾 EOS。

```python
import os
from pathlib import Path

import numpy as np

root = Path(os.environ["DATA_DIR"]) / "processed/smollm2"
tokens = np.memmap(root / "train.bin", dtype="<u2", mode="r")
offsets = np.memmap(root / "train.idx", dtype="<u8", mode="r")
first_doc = tokens[offsets[0]:offsets[1]]
```

## 训练 HySparse2

在 8 张 A100 上完成的 [305M 全量预训练实验](docs/HySparse2/hysparse2-full-training.md) 覆盖 13.34B 个目标 token。报告包含训练与验证曲线、各卡显存、吞吐变化和[分段指标 CSV](docs/HySparse2/hysparse2-full-metrics.csv)。

[训练脚本](scripts/train.py)直接读取上一步生成的 `manifest.json`、`train.bin` 和 `val.bin`。训练命令的 `--data-dir` 指向**成品目录**，环境变量 `DATA_DIR` 仍指向原始数据根目录。每次新实验使用独立的空输出目录。

在 CPU 上用小模型检查两个优化器、学习率调度、验证和保存。预览数据需至少有 257 个训练 token 和 65 个验证 token。

```bash
OMP_NUM_THREADS=2 uv run --locked --extra cpu python scripts/train.py \
  --device cpu --tiny --data-dir "$DATA_DIR/processed/preview-1000" \
  --output-dir runs/tiny --seq-len 64 --steps 4 --warmup-steps 2 --decay-steps 1 \
  --eval-batches 1 --log-every 1
```

在 8 卡训练机上用 Bash 启动 DDP。按[8 卡 A100 微批量实测](docs/HySparse2/hysparse2-micro-batch.md)，以下示例每卡每次读 4 条 2,048 token 的序列，累积 3 次梯度，每次全局更新训练 196,608 个目标 token。先按 1,000 步的完整计划运行 5 步，检查显存、吞吐和验证损失。

```bash
run=(env UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2
  uv run --locked --extra cu126 torchrun --standalone --nproc-per-node=8
  scripts/train.py --device cuda --precision bf16
  --data-dir "$DATA_DIR/processed/smollm2" --output-dir runs/hysparse2-305m
  --seq-len 2048 --batch-size 4 --grad-accum 3 --steps 1000
  --log-every 1 --eval-every 100 --eval-batches 3 --save-every 100)

"${run[@]}" --stop-after 5

# 检查日志后，在同一 Bash 环境中接着训练到第 1,000 步
"${run[@]}" --resume
```

- 完整计划由 `--steps` 或 `--train-tokens` 指定。两者都省略时按顺序训练一遍，丢弃末尾不足一次全局更新的部分。显式 token 预算必须是每步目标数的整数倍。数据不足时脚本会报错。
- Muon 和 AdamW 共享 WSD 基础学习率，默认峰值 `--lr 0.001`。预热和衰减步数默认为总步数的 2% 和 20%，向下取整。可用 `--warmup-steps`、`--decay-steps` 和 `--min-lr-ratio` 覆盖。详见[参数分组及训练约定](docs/HySparse2/training.md)。
- 输出目录包含 `config.json`、`metrics.jsonl` 和原子替换的 `latest.pt`。每次保存只保留最新检查点。中断后用相同的训练计划和输出目录加 `--resume`，去掉之前的 `--stop-after`。查看所有选项可运行 `uv run --locked --extra cpu python scripts/train.py --help`。

### 全量预训练

按上文准备好 CUDA 环境和数据后，在训练机的仓库根目录执行。下例使用新的输出目录，从头顺序训练一遍，按完整批次数计算 WSD 计划。使用本次实验的预处理数据时，共更新 67,857 步。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
uv run --locked --offline --extra cu126 torchrun \
  --standalone --nproc-per-node=8 scripts/train.py \
  --device cuda --precision bf16 --seed 42 \
  --data-dir "$DATA_DIR/processed/smollm2" \
  --output-dir "runs/hysparse2-305m-full-$(date +%Y%m%d-%H%M%S)" \
  --seq-len 2048 --batch-size 4 --grad-accum 3 \
  --lr 0.001 --grad-clip 1.0 \
  --log-every 1 --eval-every 100 --eval-batches 3 --save-every 100
```

每次验证使用同一段 196,608 个目标 token。训练日志自带每卡 PyTorch 分配峰值。如需复测整卡占用，在另一终端同步运行 `nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -lms 1000`，将输出保存到独立的 CSV 文件。

## 训练 HySparse2-Loom

[HySparse2-Loom](HySparse2-Loom/) 将原架构的 mHC 换成向量残差与逐 token 矩阵记忆，参数量 305,365,630。参见[架构、实验设置和对比记录](docs/HySparse2-Loom/README.md)。可在本地用 `uv run --locked --extra cpu python -m HySparse2-Loom` 检查规格，加 `--tiny --verbose` 查看小模型。

以下命令在仓库根目录执行。使用与基线相同的 `DATA_DIR`、CUDA 环境和 8 张 GPU。基线目录须有 `config.json` 和每步记录的 `metrics.jsonl`。新实验使用独立的输出目录。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126"
export BASELINE="runs/hysparse2-305m-full"
export RUN="runs/hysparse2-loom-305m-full"
mkdir -p runs
nohup bash HySparse2-Loom/train.sh "$RUN" >"$RUN.out" 2>&1 </dev/null &
```

- [启动脚本](HySparse2-Loom/train.sh)使用 `scripts/train.py --architecture hysparse2-loom` 训练 67,857 步。默认按每卡 4 条、累积 3 次运行。需要短测时，使用上面 HySparse2 全量命令，增加 `--architecture hysparse2-loom --stop-after 5` 并改用新的输出目录。Loom 不接受额外的 `--residual-mode`。
- `$RUN/launcher.log` 记录训练输出，`gpu.csv` 每秒采样各卡占用、利用率、功耗和温度。配置、逐步指标和原子更新的最新检查点分别位于 `$RUN/train/{config.json,metrics.jsonl,latest.pt}`。运行目录还保存提交、PID、起止时间和退出码。中断后确认原进程已退出，保留原来的目录和配置，在启动命令的 `"$RUN"` 后加 `--resume`。
- 每分钟自动更新 `$RUN/train/comparison.json` 和 `comparison.csv`，退出时再更新一次。两组数据、步数预算、学习率、批次、优化器、验证设置必须对齐。损失取最近至多 100 步均值，吞吐取起点到当前步的总目标数除以训练循环总时间，峰值显存取所有卡和所有已记录步骤的最大值。验证差值为 Loom 减基线，只有同一步均有验证结果时才计算。
- 重算对比可执行 `python3 HySparse2-Loom/compare.py --baseline "$BASELINE" --run "$RUN/train"`。对已保存的 Loom 检查点做 PPL、MQAR、RULER 或似然评测时，使用 `--adapter hysparse2-loom --checkpoint "$RUN/train/latest.pt"` 并指定新的评测输出目录。

[全量训练对比与曲线](docs/HySparse2-Loom/full-training.md)和[最终模型评测](docs/HySparse2-Loom/evaluation/README.md)记录了两组第 67,857 步的结果。完整验证集上，原 HySparse2 和 Loom 的 PPL 分别为 9.1314 和 8.9913。

### 复跑 Loom 最终模型评测

先准备[验证数据](#评测完整验证集和分领域-ppl)、[RULER](#准备评测数据) 和 [PG-19 与选择题](#pg-19-和选择题似然评测)。以下 Bash 命令使用本轮从第 2,000 步续训的目录。更换检查点时修改 `CK`，每次运行使用独立输出目录。

```bash
(
  set -euo pipefail
  export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
  CK=runs/hysparse2-loom-305m-global-full/train/latest.pt
  OUT="runs/eval-loom-$(date +%Y%m%d-%H%M%S)"
  mkdir "$OUT"
  run_loom_evaluation() {
    local stage=$1 script=$2
    shift 2
    uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
      "scripts/$script" --adapter hysparse2-loom --device cuda --precision bf16 \
      --checkpoint "$CK" --output-dir "$OUT/$stage" "$@" 2>&1 | tee "$OUT/$stage.log"
  }
  run_loom_evaluation perplexity evaluate.py --data-dir "$DATA_DIR/processed/smollm2" \
    --batch-size 4 --log-every 100
  for mode in full cached; do
    stage=mqar
    if [[ $mode == cached ]]; then stage=mqar-cached; fi
    run_loom_evaluation "$stage" evaluate_mqar.py --forward-mode "$mode" \
      --lengths 2048 4096 8192 16384 --pairs 64 --sequences 512 --seed 42 --batch-size 2
  done
  run_loom_evaluation ruler evaluate_ruler.py --data-dir "$DATA_DIR/benchmarks/hysparse2-v1/ruler" \
    --batch-size 16 --max-gap 32
  run_loom_evaluation likelihood evaluate_likelihood.py --data-dir "$DATA_DIR/benchmarks/likelihood-v1/prepared" \
    --lengths 2048 4096 8192 16384 --stride 1024 --batch-size 64 --pg-batch-size 4
  export UV_PROJECT_ENVIRONMENT="$PWD/runs/venv-benchmarks"
  uv run --locked --offline --no-dev --extra benchmarks python scripts/analyze_ruler.py \
    --data-dir "$DATA_DIR/benchmarks/hysparse2-v1/ruler" --run-dir "$OUT/ruler" > "$OUT/ruler/diagnostics.json"
  uv run --locked --offline --no-dev --extra benchmarks python scripts/analyze_likelihood.py \
    --data-dir "$DATA_DIR/benchmarks/likelihood-v1/prepared" --run-dir "$OUT/likelihood" \
    --books-csv "$OUT/likelihood/pg19-books.csv" > "$OUT/likelihood/diagnostics.json"
)
```

### RULER 多目标检索诊断

[诊断报告和逐题数据](docs/HySparse2-Loom/multitarget/README.md)覆盖单键多值和多键多查询。使用上次评测的权重、题库和逐题输出。运行前会校验它们与仓库中两份 `evaluation/ruler.json` 的摘要一致。下列路径均相对仓库根目录，`DATA_DIR` 指向数据根目录。

```bash
(
  set -euo pipefail
  export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
  export TOKENIZERS_PARALLELISM=false
  OUT="runs/multitarget-$(date +%Y%m%d-%H%M%S)"
  run_diagnosis() {
    uv run --locked --offline --no-sync --extra cu126 torchrun --standalone --nproc-per-node=8 \
      scripts/diagnose_multitarget.py --device cuda --precision bf16 \
      --data-dir "$DATA_DIR/benchmarks/hysparse2-v1/ruler" \
      --adapter "$1" --checkpoint "$2" --archive "$3" --output-dir "$OUT/$4/$1" "$5"
  }
  for stage in probes separators; do
    option=--generate-lists
    if [[ "$stage" == separators ]]; then option=--separator; fi
    run_diagnosis hysparse2 runs/hysparse2-305m-full/latest.pt \
      runs/ruler-hysparse2-305m-800cf58-20261222/eval "$stage" "$option"
    run_diagnosis hysparse2-loom runs/hysparse2-loom-305m-global-full/train/latest.pt \
      runs/eval-loom-305m-bbf7658-20261229/ruler "$stage" "$option"
  done
  uv run --locked --offline --no-sync --extra cu126 python scripts/analyze_multitarget.py \
    --probes "$OUT/probes" --separators "$OUT/separators" --output-dir "$OUT/analysis"
)
```

`--generate-lists` 执行证据与读取干预，并独立生成四个七位数字。`--separator` 按历史批次配对生成，只干预第一个数字后的分隔符。保留原生 BF16 动态缓存路径。调试可加 `--lengths 2048 --samples 4`，最终汇总要求两模型、四档长度、每项 100 题的完整记录。

### 同类型干扰下的键值检索

[配对实验报告](docs/HySparse2-Loom/key-binding/README.md)使用自定义的 RULER 衍生题。脚本从已准备好的 RULER 中取背景和键，在内存中重新生成 16 条同格式事实。单键多值、多键多查询各 100 对，每对只替换查询键。每个长度、每种任务内的目标数在 2 到 6 间均衡随机分配。评测不依赖上次的模型输出。

```bash
(
  set -euo pipefail
  export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
  export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
  OUT="runs/key-binding-$(date +%Y%m%d-%H%M%S)"
  evaluate_binding() {
    uv run --locked --offline --no-sync --extra cu126 torchrun --standalone --nproc-per-node=8 \
      scripts/evaluate_key_binding.py --device cuda --precision bf16 \
      --data-dir "$DATA_DIR/benchmarks/hysparse2-v1/ruler" --pairs 100 --seed 42 --batch-size 16 \
      --adapter "$1" --checkpoint "$2" --output-dir "$OUT/$1"
  }
  evaluate_binding hysparse2 runs/hysparse2-305m-full/latest.pt
  evaluate_binding hysparse2-loom runs/hysparse2-loom-305m-global-full/train/latest.pt
  uv run --locked --offline --no-sync --extra cu126 python scripts/analyze_key_binding.py \
    --run-dir "$OUT" --output-dir "$OUT/analysis"
)
```

自由生成和仅改首个分隔符各最多生成 128 个 token。候选排序独立运行，按数字做束宽 3 的去重搜索，固定生成 6 个候选，共 126 次下一 token 预测。每种策略在两架构间使用相同预算。实际目标数仅在评分时用于截取排序前 N 项。原始生成文本留在运行目录，汇总输出 `questions.csv` 和 `summary.json`。

### Loom 预填充性能对照

[8 卡实测报告与曲线](docs/HySparse2-Loom/prefill-p0/README.md)记录了同一 Loom 检查点优化前后的性能。16K、每卡 1 条时，8 卡预填充吞吐从 57,775 提至 430,579 tokens/s，首 token 延迟从 2,304.3 降至 342.3 ms。MQAR、RULER 和 PG-19 的四档逐样本文件均与优化前一致。

Loom 的 `prefill()` 默认启用 P0。用同一份权重交替测量优化前的完整主干前向与 P0，每次使用已载入 GPU 的同一批验证集提示。每卡批量 1 和 4，先核对缓存与首 token 的 logits，再各测 6 次。以下命令在仓库根目录运行。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/benchmark_loom_prefill.py --data-dir "$DATA_DIR/processed/smollm2" \
  --checkpoint runs/hysparse2-loom-305m-global-full/train/latest.pt \
  --output-dir "runs/loom-prefill-$(date +%Y%m%d-%H%M%S)" \
  --lengths 2048 4096 8192 16384 --batch-sizes 1 4 --repeats 6
```

与生成接口相同，长度为 L 的提示先预填充前 L−1 个 token，再用末 token 解码并取 argmax。每轮按最慢进程统计预填充时间和首 token 延迟，汇总取中位数。吞吐用全局预填充 token 数除以预填充时间。输出 `results.json` 保留逐卡测量值、数值一致性检查、纯预填充和截至首 token 的 PyTorch 峰值分配量。复跑上节评测时，MQAR 的 `cached`、RULER 和 PG-19 会使用 P0，MQAR 的 `full` 可作为对照。

### HySparse2 和 Loom 的预填充与连续解码

[8 卡批量推理对比、性能曲线及逐卡数据](docs/HySparse2-Loom/inference-p1-p2/README.md) · [HySparse2 预填充裁剪验证](docs/HySparse2/inference-p1-p2/README.md)

HySparse2 的 `prefill` 默认裁剪第 6 层及后续局部层中不参与缓存构建的查询（P1）。Loom 保留 P0。两者都可选择固定容量 KV 和 CUDA Graph 单步回放（P2）。通用生成接口传 `cuda_graph=True` 或运行 RULER 时加 `--cuda-graph`，每批捕获一次，要求每条提示至少两个 token。验证集和正式评测默认仍用动态解码。静态长度和掩码可能引起 BF16 舍入差异。

以下命令用两份最终检查点测量 8 卡独立请求并行。使用独立的输出目录，按验证流为每个进程分配不同的完整提示。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=4
OUT="runs/decode-$(date +%Y%m%d-%H%M%S)"
for arch in hysparse2 hysparse2-loom; do
  ckpt=runs/hysparse2-305m-full/latest.pt
  if [ "$arch" = hysparse2-loom ]; then
    ckpt=runs/hysparse2-loom-305m-global-full/train/latest.pt
  fi
  uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
    scripts/benchmark_decode.py --adapter "$arch" --checkpoint "$ckpt" \
    --data-dir "$DATA_DIR/processed/smollm2" --output-dir "$OUT/$arch" \
    --lengths 2048 16384 --batch-sizes 1 4 8 16 32 64 \
    --prefill-token-limit 131072 --steps 32 --repeats 3
done
```

`results.json` 记录各卡各轮的预填充、首 token、后续逐步解码、峰值分配、分配器保留量、缓存容量和数值检查。每轮取最慢卡再取中位数。预填充按整条提示分批，解码使用完整批量。首 token 包含静态缓存重置，建图开销单列。使用 `HySparse2.decode.StaticDecoder` 时，在相同精度环境里传入评估模式的模型、原生前缀缓存和最大总长度。调用 `decode` 传入形状为 `[B, 1]` 的 long token，返回的 logits 在下次回放时覆盖。对同批量、同精度且容量足够的新前缀可用 `reset` 复用捕获的图。

### Loom P3 融合内核对照

[8 卡实测报告和性能曲线](docs/HySparse2-Loom/inference-p3/README.md) · [数值与性能汇总](docs/HySparse2-Loom/inference-p3/summary.csv)

P3 使用 CUDA Triton 融合 Loom 读出、写入、移位和旁路门控。适用于 SM80 及以上 GPU 上的 BF16 推理，当前支持 8 个头、16 个记忆槽、每头 128 维。CUDA 版 PyTorch 环境已包含 Triton，CPU 和训练路径不需要导入该模块。模型默认使用原生端口。在 `LoomForCausalLM` 实例上设置 `model.model.triton_ports = True`，在 `eval()`、关闭梯度和 CUDA BF16 autocast 下执行。切换路径后重新创建 StaticDecoder，已经捕获的图不会自动更换内核。RULER 使用 `--adapter hysparse2-loom --triton-ports`，可叠加 `--cuda-graph`。

以下命令在同一检查点上比较原生与 Triton 路径。两者都使用 P0 预填充和 P2 静态解码，另测原生动态缓存的逐步时间。程序交替切换各档批量的测试顺序，记录各卡的预填充与解码性能、分段显存、缓存及全词表 logits 差异、同历史选词与自由生成差异。编译和首次建图在热运行计时之外。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=4
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/benchmark_loom_ports.py --data-dir "$DATA_DIR/processed/smollm2" \
  --checkpoint runs/hysparse2-loom-305m-global-full/train/latest.pt \
  --output-dir "runs/loom-ports-$(date +%Y%m%d-%H%M%S)" \
  --lengths 2048 16384 --batch-sizes 1 4 8 16 32 64 \
  --prefill-token-limit 131072 --steps 32 --repeats 3
```

### HySparse2-GR 305M

[`hysparse2-gr`](HySparse2-GR/model.py) 将原版 23 层的注意力、FFN 残差和最后的四路聚合换成门控读写。每次读取先将各路单独做无仿射 RMS 归一化，再由秩 2 投影生成逐元素读门，门控后按四路求均值。写门为每路一个 0 到 2 的标量，跳连保留原值。末端只读。设计参考 [Qwen4 Gated Residual](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)，为保留 HySparse2 的 FFN 宽度、原有可学习 RMSNorm 和 305M 预算缩小了读门秩。实际参数量 305,396,896。连接矩阵和原 mHC 一样归 AdamW，主干线性投影归 Muon。训练时重算门控激活，评测检查点用 `--adapter hysparse2-gr`。

以下命令使用已准备好的 CUDA 版 uv 环境，在完整 67,857 步 WSD 的第 2,000 步停止。显存和吞吐记录覆盖整个优化器步，验证和保存单独进行。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
RUN="runs/hysparse2-gr-305m-$(date +%Y%m%d-%H%M%S)"
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/train.py --architecture hysparse2-gr --device cuda --precision bf16 \
  --data-dir "$DATA_DIR/processed/smollm2" --seed 42 --stop-after 2000 \
  --output-dir "$RUN/train" \
  --seq-len 2048 --batch-size 4 --grad-accum 3 --lr 0.001 --grad-clip 1.0 \
  --log-every 1 --eval-every 100 --eval-batches 3 --save-every 100
```

复现 [GR、原版和全层 Loom 的 2,000 步对比](docs/HySparse2-GR/README.md)时，使用两组原始训练日志和上面的 GR 日志。脚本核对 GR 仅替换残差、数据清单与训练配置一致，并对齐每一步的学习率、累计 token 及验证位置。

```bash
python3 HySparse2-Loom/compare_hybrid.py --steps 2000 \
  --baseline runs/hysparse2-305m-full \
  --loom runs/hysparse2-loom-305m-global-full/train \
  --gr "$RUN/train" --output-dir "$RUN/comparison"
```

### P4 Hybrid Loom 305M

`hysparse2-hybrid-loom` 在第 6 层全注意力和第 12、18 层锚点使用 Loom，另外 10 层局部注意力和 10 层稀疏注意力沿用四路 `mhc_identity`。Loom 读取流均值并向各路加回相同的向量增量。矩阵记忆在第 6 层初始化，跨过 mHC 层传到锚点。第 18 层只读取记忆。最后一个锚点的向量 FFN 宽度为 2,864，总参数量 305,369,150。使用 `--adapter hysparse2-hybrid-loom` 加载该架构的检查点。

从头运行前 2,000 步，沿用两个基线的一轮 67,857 步 WSD 计划。停止点使用 `--stop-after`，以便预热仍在第 1,357 步结束。以下命令使用已准备好的 CUDA 版 uv 环境。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
RUN="runs/hysparse2-hybrid-loom-305m-$(date +%Y%m%d-%H%M%S)"
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/train.py --architecture hysparse2-hybrid-loom --device cuda --precision bf16 \
  --data-dir "$DATA_DIR/processed/smollm2" --seed 42 --stop-after 2000 \
  --output-dir "$RUN/train" \
  --seq-len 2048 --batch-size 4 --grad-accum 3 --lr 0.001 --grad-clip 1.0 \
  --log-every 1 --eval-every 100 --eval-batches 3 --save-every 100
```

用两个原始全量训练目录的前 2,000 步复现[三组训练对比](docs/HySparse2-Loom/hybrid-p4/README.md)。每个输入目录需要 `config.json` 和逐步记录的 `metrics.jsonl`。脚本核对训练配置、累计 token、学习率及验证步数，输出 `steps.csv` 和 `summary.json`。

```bash
python3 HySparse2-Loom/compare_hybrid.py --steps 2000 \
  --baseline runs/hysparse2-305m-full \
  --loom runs/hysparse2-loom-305m-global-full/train \
  --hybrid "$RUN/train" --output-dir "$RUN/comparison"
```

### 单独裁剪嵌入写地址偏置

在原 Loom 上启用 `--loom-embed-bias-clip 1.0`，将 `model.embed_write.up.bias` 的 128 个参数作为一组，其余所有参数作为另一组。DDP 完成同步与梯度累积后，各组只裁剪一次。偏置组使用指定阈值，其他参数共用 `--grad-clip` 的阈值。省略该选项时，全模型仍共用一个裁剪系数。

以下命令使用原 Loom 的逐步日志作基线。两次训练的模型配置必须相同。沿用上节的训练环境，从头训练并在第 500 步保存和退出，保留全量计划的学习率曲线。

```bash
RUN=runs/hysparse2-loom-305m-bias-clip-500
BASELINE=runs/hysparse2-loom-305m-full/train nohup bash HySparse2-Loom/train.sh "$RUN" \
  --loom-embed-bias-clip 1.0 --stop-after 500 >"$RUN.out" 2>&1 </dev/null &
```

日志的 `grad_norm` 仍为裁剪前的全模型 L2 范数。`embed_address_bias_grad_norm` 和 `other_grad_norm` 记录两组裁剪前的范数，`embed_address_bias_clip_multiplier` 和 `other_clip_multiplier` 记录各自的缩放系数。`post_clip_grad_norm` 按缩放后的两组范数合成。两组阈值都为 1.0 时，合并后的范数上限为 √2。断点恢复时保留偏置阈值并加上 `--resume`，如需越过第 500 步则移除或提高停止步数。

参见[500 步单独裁剪对照实验](docs/HySparse2-Loom/bias-clip-500.md)，包含验证损失、裁剪前后的梯度范数与分组缩放系数。

#### 从各自的第 500 步检查点续训到第 2,000 步

确认两份源运行均已停止，且最新检查点和日志均停在第 500 步。在仓库根目录沿用上面的 `DATA_DIR` 和 CUDA 环境，复制各自的训练状态到新目录，再依次使用全部 8 张卡。以下命令保留源检查点，并在目标目录已存在时退出。

```bash
(
  set -euo pipefail
  original=runs/hysparse2-loom-305m-global-2000
  clipped=runs/hysparse2-loom-305m-bias-clip-2000
  mkdir "$original" "$clipped"
  mkdir "$original/train" "$clipped/train"
  cp runs/hysparse2-loom-305m-full/train/{latest.pt,config.json,metrics.jsonl} "$original/train/"
  cp runs/hysparse2-loom-305m-bias-clip-500/train/{latest.pt,config.json,metrics.jsonl} "$clipped/train/"
  BASELINE=runs/hysparse2-305m-full bash HySparse2-Loom/train.sh "$original" --resume --stop-after 2000
  BASELINE="$original/train" bash HySparse2-Loom/train.sh "$clipped" --resume --loom-embed-bias-clip 1.0 --stop-after 2000
)
```

`--stop-after 2000` 指定累计停止步数。两组都沿用原 67,857 步的 WSD 计划，第 1,357 步达到峰值学习率。见[预热结束后的对比](docs/HySparse2-Loom/bias-clip-2000.md)。

### 从头验证嵌入写地址输入归一化

`--loom-embed-address-norm` 仅在初始记忆的地址投影前对词向量做无可学习参数的 RMSNorm，保留写入偏置、门控、内容和向量残差的原始路径。该选项默认关闭。以下命令沿用上节的 `DATA_DIR`、`BASELINE` 和 CUDA 环境，在独立目录从头训练 500 步。

```bash
RUN=runs/hysparse2-loom-305m-address-norm-500
nohup bash HySparse2-Loom/train.sh "$RUN" --loom-embed-address-norm --stop-after 500 \
  >"$RUN.out" 2>&1 </dev/null &
```

`--stop-after 500` 只设置本次停止位置，原 67,857 步的 WSD 计划及 1,357 步预热保持不变。检查点将开关记在 `model.embed_address_norm` 中。若从该检查点继续训练，需保留归一化参数、加上 `--resume` 并移除或增大停止步数。旧版 Loom 检查点仍用原命令恢复。

Loom 的每条训练记录还包含嵌入写地址偏置的裁剪前梯度范数 `embed_address_bias_grad_norm`，以及它在全局梯度平方和中的占比 `embed_address_bias_fraction`。两项都取当前日志步的全局梯度。跨步平均训练损失的口径保持不变。

[500 步实验报告和训练曲线](docs/HySparse2-Loom/address-norm-500.md)记录了与原 Loom 和 mHC 的配对结果、额外验证片段及梯度重放数据。

### 从 Loom 检查点重放梯度

用 [gradients.py](HySparse2-Loom/gradients.py) 在 CPU 上重放检查点之后的第一步。以下命令沿用上面的训练环境，先用硬链接保留当前检查点，再用独立进程做前向和反向。训练脚本通过原子替换更新 `latest.pt`，因此同一文件系统内的链接始终指向取样时的版本。

```bash
OUT=$(mktemp -d "$RUN/gradients.XXXXXX")
ln "$RUN/train/latest.pt" "$OUT/checkpoint.pt"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  nice -n 15 uv run --locked --extra cu126 torchrun --standalone --nproc-per-node=4 \
  HySparse2-Loom/gradients.py --checkpoint "$OUT/checkpoint.pt" \
  --data-dir "$DATA_DIR/processed/smollm2" --masked-cpu --output "$OUT/gradients.json"
```

重放会校验数据清单、汇总完整全局批次的梯度，输出分层、分参数及读写端口统计。它不更新模型或优化器。保留一个旧检查点约需 2.5 GiB，CPU 和内存占用也可能影响同机训练吞吐。可用 `--sequences 1` 做单序列试跑，或用 `--data-step N` 指定其他数据批次。只有完整重放紧随检查点的原批次，才能直接核对训练日志。见[第 301、401 步梯度分析](docs/HySparse2-Loom/gradients.md)。

### 将嵌入写地址偏置固定为零

[bias_ablation.py](HySparse2-Loom/bias_ablation.py) 在独立进程里从每个检查点恢复两份模型和优化器状态，依次运行原配置与 `embed_write.up.bias` 固定为零的配置。每组先评测原验证切片，再按原 WSD 和数据顺序更新。脚本只在新目录写入 `metrics.jsonl`，不会保存权重或续写正式训练日志。

以下示例需要与训练相同的 8 张空闲 GPU 和 CUDA 环境。`SNAPSHOTS` 指向事先保留检查点的目录。`--steps` 只影响最后一个检查点，之前的每组均运行一步。只有单个检查点时也可直接传入其路径。

```bash
OMP_NUM_THREADS=2 uv run --locked --extra cu126 torchrun --standalone --nproc-per-node=8 \
  HySparse2-Loom/bias_ablation.py --data-dir "$DATA_DIR/processed/smollm2" \
  --checkpoints "$SNAPSHOTS/loom-300.pt" "$SNAPSHOTS/loom-400.pt" "$SNAPSHOTS/loom-500.pt" \
  --steps 20 --output runs/loom-bias-comparison
```

参见[三个检查点的配对结果与 20 步训练曲线](docs/HySparse2-Loom/bias-ablation.md)。

## 评测完整验证集和分领域 PPL

HySparse2 305M 最终检查点在 156,064,037 个验证目标上的 PPL 为 **9.1314**。详见[分领域评测报告](docs/HySparse2/evaluation/perplexity.md)和[原始结果 JSON](docs/HySparse2/evaluation/perplexity.json)。

[评测入口](scripts/evaluate.py) 从原生检查点读取模型配置和序列长度，无需加载优化器到 GPU。以下命令评测 HySparse2 305M 的最终检查点。将 `--checkpoint` 指向实际训练输出中的 `latest.pt`，每次评测使用新的空目录。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/evaluate.py --adapter hysparse2 --device cuda --precision bf16 \
  --checkpoint runs/hysparse2-305m-full/latest.pt \
  --data-dir "$DATA_DIR/processed/smollm2" \
  --output-dir "runs/eval-hysparse2-305m-$(date +%Y%m%d-%H%M%S)" \
  --batch-size 4 --log-every 100
```

- 只需同一次预处理的 `manifest.json`、`val.bin`、`val.idx` 和 `val.src`。程序校验检查点中的清单摘要、验证文件校验和、文档边界和来源计数。单卡可用 `python scripts/evaluate.py` 取代上面的 `torchrun` 和进程参数。
- 沿用训练时的定长分块、EOS 和跨文档注意力。每个目标仅计一次，按目标 token 所属文档归入 FineWeb-Edu、FineMath-4+ 或 CodeParrot-Clean。忽略开头无前文的一个 token 和尾部补齐位置。各进程汇总负对数似然之和与有效目标数，按 `PPL = exp(总负对数似然 / 目标数)` 计算。
- `metrics.jsonl` 记录累计进度。`results.json` 含整体和分领域的目标数、负对数似然总和、平均损失和 PPL，以及各卡目标数、峰值显存、吞吐和版本信息。`training_prefix` 单独报告训练时固定验证片段的结果，用于核对口径，不重复计入整体。没有目标的分组返回 `null` 损失和 PPL。
- 其他架构可在 [evaluation/adapters](evaluation/adapters/) 注册适配器，提供检查点步数、数据摘要、序列长度、默认批量、训练验证目标数及未移位的 logits，复用同一套[评测逻辑](evaluation/perplexity.py)。

## MQAR 长上下文检索评测

HySparse2 305M 最终检查点的实测数据见[窗口外 Top-K 命中率与答题正确率](docs/HySparse2/evaluation/mqar.md)。

[评测脚本](scripts/evaluate_mqar.py) 使用 [MQAR](https://arxiv.org/abs/2312.04927) 的长间隔变体，在原生检查点上做零样本评测。样本在线合成，无需预训练数据或额外下载。默认评测训练长度 2,048 及 4,096、8,192、16,384 三档外推长度。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/evaluate_mqar.py --adapter hysparse2 --device cuda --precision bf16 \
  --checkpoint runs/hysparse2-305m-full/latest.pt \
  --forward-mode full --lengths 2048 4096 8192 16384 --pairs 64 --sequences 512 --seed 42 \
  --batch-size 2 --output-dir "runs/mqar-hysparse2-305m-$(date +%Y%m%d-%H%M%S)"
```

- 每条序列开头放置互不重复的单 token 键值对，末尾以随机顺序查询每个键一次。间隔和查询之间用排除全部键值的随机 token 填充。每个长度复用同一批键值、查询排列和样本编号。所有证据均在窗口外，每个查询的可选位置数严格大于 K。
- 默认整段前向，仅在查询位置投影词表。可用 `--forward-mode cached` 先预填充 KV 缓存再计算末尾的查询区间。BF16 下两种计算路径的结果可能略有差异，跨模型比较时固定前向方式。
- 直接读取两个锚点传给稀疏层的窗口外索引。在重复键位置读取预测，统计原始键、原始值及同一锚点同时选中两者的比例。每个锚点只计一次。对照为同序列其余值的入选率和按每个查询实际候选数计算的均匀随机命中率。
- `results.json` 记录逐长度、逐锚点结果。主要指标 `mean_value_rate` 对锚点和查询等权平均，`any_value_rate` 表示至少一个锚点命中。另报全词表和仅限本序列候选值的 Top-1 正确率。`metrics.jsonl` 记录进度，`sequences-<长度>.jsonl` 保存逐样本计数，支持配对比较。

## 准备评测数据

使用独立的 uv 环境运行[数据准备脚本](scripts/prepare_benchmarks.py)。`DATA_DIR` 与预训练使用同一数据根目录。新实验使用新目录，避免覆盖已有测试集。

```bash
export BENCH="$DATA_DIR/benchmarks/hysparse2-v1"
export UV_PROJECT_ENVIRONMENT="$PWD/runs/venv-benchmarks"
uv sync --locked --no-dev --extra benchmarks
uv run --locked --no-dev --extra benchmarks python scripts/prepare_benchmarks.py \
  --output-dir "$BENCH" --lengths 2048 4096 8192 16384 --samples 100 --seed 42 --workers 16
```

- [数据来源与校验值](scripts/benchmark_sources.json)固定全部原始文件。脚本在 `raw/` 下校验 GSM8K、HumanEval+、MBPP+ 和 RULER 的原始数据。后续可用 `--offline` 读取已有缓存，`--tokenizer-json` 可指定训练版本分词器。
- [RULER v1](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts) 使用原始 Base 模板及答案前缀，按 SmolLM2 分词器计长。生成器从已校验的临时副本运行。英文词表直接按 LFS 摘要校验，作文背景使用官方拼接顺序中排在最前的 49 个文本文件，足以覆盖 16K。QA 超长时逐篇减少干扰文档，保留原问题与支持文档。
- 每档生成 13 项任务，输出到 `ruler/<长度>/<任务>/test.jsonl`。清单 `ruler/manifest.json` 记录生成参数、样本数、长度范围和文件摘要。长度上限含各任务的生成预算。样本和权重均不入库。
- GSM8K 训练集和测试集分别有 7,473 和 1,319 题，HumanEval+ v0.1.10 有 164 题，MBPP+ v0.2.0 有 378 题。此步骤只准备并校验这些数据。后续代码评测使用单独的 EvalPlus 镜像，RULER 不依赖 Docker。

要同时准备后续代码评测的依赖，可以预取固定版本的镜像。此命令不执行模型生成的代码。

```bash
docker pull ganler/evalplus@sha256:26b118098bef281fe8dfe999bf05f1d5b45374b4e6c00161ec0f30592aef4740
```

## RULER 长上下文评测

先按[数据准备步骤](#准备评测数据)生成测试集。使用已有数据时，只需设置 `BENCH` 并确认检查点路径。参见 [HySparse2 305M 的 2K 至 16K 实测报告](docs/HySparse2/evaluation/ruler.md)。

```bash
export BENCH="$DATA_DIR/benchmarks/hysparse2-v1"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/evaluate_ruler.py --adapter hysparse2 --device cuda --precision bf16 \
  --checkpoint runs/hysparse2-305m-full/latest.pt --data-dir "$BENCH/ruler" \
  --batch-size 16 --max-gap 32 --output-dir runs/ruler-hysparse2-305m
```

[通用生成接口](evaluation/generation.py)按批预填充 KV，变长输入在各自行的提示结束后才开始贪心生成，支持 EOS、停止序列及逐样本生成上限。RULER 只用 EOS 和任务长度上限。输入不包含参考答案字段，评分只读取模型新生成的文本。

[评测脚本](scripts/evaluate_ruler.py)默认覆盖清单中的全部长度，可用 `--lengths` 选取子集。每卡按批原子保存结果。中断后保持代码、数据、权重和参数一致，使用相同输出目录并追加 `--resume`。各长度目录下有逐卡进度、逐题预测和分任务汇总。总表为 `results.json`，事件日志为 `metrics.jsonl`。QA 匹配任一参考答案即得分，其他任务按命中的目标比例计分，最终报告 13 项任务的算术平均分。

[离线分析脚本](scripts/analyze_ruler.py)用 CPU 校验测试集、预测和汇总得分，按训练序列长度筛选远距离检索题，并统计每道多目标检索题找到了几个答案。分析其他运行时，将 `--run-dir` 指向含 `results.json` 和各长度预测文件的目录。

```bash
UV_PROJECT_ENVIRONMENT="$PWD/runs/venv-benchmarks" \
  uv run --locked --offline --no-dev --extra benchmarks python scripts/analyze_ruler.py \
  --data-dir "$BENCH/ruler" --run-dir runs/ruler-hysparse2-305m
```

## PG-19 和选择题似然评测

[HySparse2 305M 评测报告](docs/HySparse2/evaluation/likelihood.md)包含四档上下文的 PG-19 困惑度、逐书对比和四个零样本任务的准确率。

使用与训练相同的 SmolLM2 分词器。数据准备只需要项目基础依赖，GPU 推理使用已有的 cu126 环境。[数据版本与校验值](scripts/likelihood_sources.json)固定了 PG-19 测试集及官方书目、HellaSwag、PIQA、ARC-Easy 和 WinoGrande 的文件。使用新的输出目录，脚本会保留原始文件并在校验后生成 `prepared/manifest.json`。

```bash
export LL_BENCH="$DATA_DIR/benchmarks/likelihood-v1"
export UV_PROJECT_ENVIRONMENT="$PWD/runs/venv-benchmarks"
uv sync --locked --no-dev --extra benchmarks
uv run --locked --no-dev --extra benchmarks python scripts/prepare_likelihood.py \
  --output-dir "$LL_BENCH"

export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/evaluate_likelihood.py --adapter hysparse2 --device cuda --precision bf16 \
  --checkpoint runs/hysparse2-305m-full/latest.pt --data-dir "$LL_BENCH/prepared" \
  --lengths 2048 4096 8192 16384 --stride 1024 --batch-size 64 --pg-batch-size 4 \
  --output-dir runs/likelihood-hysparse2-305m
```

- 已有 `raw/` 缓存时，可给数据脚本追加 `--offline --tokenizer-json "$BENCH/ruler/tokenizer.json"`。准备脚本按官方书目核对 PG-19 的顺序与词数，逐本分词。选择题联合编码上下文及续写，并校验分词边界。
- 通过 `--tasks pg19 hellaswag piqa arc_easy winogrande` 选择一项或多项，默认全部执行。PG-19 每本书用一个 EOS 起始，按固定步长滑动，历史只预填充 KV，各目标只计一次。汇总同一总负对数似然，分别按 token 数和官方词数换算 PPL。
- 选择题使用零样本模板，按各选项续写的条件对数似然之和选答案，同时报告按选项字符数归一化的结果。WinoGrande 将选项填入空格后比较相同后缀，只报告原始准确率。`--batch-size` 以每卡选项数计，`--pg-batch-size` 以每卡窗口数计。
- `results.json` 保存汇总、分卡统计和摘要，`metrics.jsonl` 记录进度。各任务的 `predictions.jsonl` 保存逐题得分或逐窗口负对数似然。中断后可用相同参数追加 `--resume`，校验配置并复用已完成的批次。

在 CPU 上[复核评分](scripts/analyze_likelihood.py)并导出逐书统计。脚本校验清单、输入和预测文件的 SHA-256，检查所有题目与窗口的覆盖，重新计算准确率、PPL 和配对差异。兼容上述命令选出的任务子集。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/runs/venv-benchmarks"
export LL_RUN="runs/likelihood-hysparse2-305m"
uv run --locked --offline --no-dev --extra benchmarks python scripts/analyze_likelihood.py \
  --data-dir "$LL_BENCH/prepared" --run-dir "$LL_RUN" --books-csv "$LL_RUN/pg19-books.csv" \
  > "$LL_RUN/diagnostics.json"
```

## GSM8K 和 EvalPlus 评测

先[准备评测数据](#准备评测数据)及固定摘要的 EvalPlus 镜像。用同一份 Base 检查点和分词器生成答案。可用 `--tasks` 选择任务子集。以下命令先生成代码，便于在数学评测期间单独启动 CPU 测试。

```bash
export BENCH="$DATA_DIR/benchmarks/hysparse2-v1"
export OUT="runs/hysparse2-305m-gsm8k-evalplus"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
UV_PROJECT_ENVIRONMENT="$PWD/.venv-cu126" \
  uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/evaluate_generation.py --adapter hysparse2 --device cuda --precision bf16 \
  --checkpoint runs/hysparse2-305m-full/latest.pt --data-dir "$BENCH" \
  --tasks humaneval mbpp gsm8k --batch-size 16 --max-gap 64 --output-dir "$OUT"
```

[生成脚本](scripts/evaluate_generation.py)每题贪心续写一次，遇 EOS 或生成 512 个 token 停止。检查输入和生成预算之和不超过训练长度。保存原始续写后，按解码文本中的首个停止字符串截取本题答案。各任务的 `predictions.jsonl` 按原始题序排列。总表 `results.json` 记录生成统计和数学分数。中断后可对相同的提交、参数、数据和输出目录追加 `--resume`，脚本逐批校验并复用已保存的预测。

- [GSM8K](evaluation/gsm8k.py) 使用训练集前 8 题作为推理示例，移除计算器标注。遇到下一题标记时截断，按 [OpenAI 评分规则](https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py)匹配首个 `#### ` 标记后的数字，去掉千位逗号再做字符串精确比较。另报提取成功率和末尾数字命中率。
- [代码补全](evaluation/evalplus.py)使用 HumanEval+ 和 MBPP+ 自带的提示，按固定镜像内的直接补全规则截断。单独运行下方[评分脚本](scripts/score_evalplus.py)调用官方清洗函数和基础、增强测试。每题一份提交，增强版 Pass@1 要求同时通过基础和额外测试。

```bash
UV_PROJECT_ENVIRONMENT="$PWD/runs/venv-benchmarks" \
  uv run --locked --offline --no-dev --extra benchmarks python scripts/score_evalplus.py \
  --data-dir "$BENCH" --run-dir "$OUT" --tasks humaneval mbpp
```

评分按任务启动断网的非特权用户容器，根文件系统只读，通过标准输入传递单个测试集及预测，不挂载宿主目录。每个容器限制 10 个 CPU、12 GiB 内存、256 个进程及 20 分钟总时间。保留 EvalPlus 默认的逐题超时。运行后查看各任务目录的 `evalplus.json`、`evalplus.jsonl` 和 `evalplus.log`。对同一命令追加 `--reference-control` 可在新容器中单独测试数据集的参考实现，结果以 `control` 命名，与模型分数分开。已完成的评分文件不会被覆盖。可用 `--output-dir` 指向新目录，对同一份逐题预测重新评分。

镜像自带的评分器漏记了 HumanEval 第 32 题通过的测试用例。评分脚本在容器临时目录中补齐这两行，并校验整个文件的 SHA-256 与 [EvalPlus 上游实现](https://github.com/evalplus/evalplus/blob/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/evalplus/eval/__init__.py#L185-L189)一致。测试子进程的虚拟内存上限设为 8 GiB，以容纳 MBPP+ 的大规模组合用例。

如需检查函数体起始缩进的影响，可在生成命令中改用 `--tasks humaneval --humaneval-indent` 并指定独立输出目录，评分时相应设置 `--run-dir` 和 `--tasks humaneval`。此对照只在提示末尾增加四个空格，与默认补全结果分开报告。

## 开发检查

```bash
uv run --locked --extra cpu pytest -q
uv run --locked --extra cpu ruff check HySparse2 evaluation scripts tests
uv run --locked --extra cpu ruff format --check HySparse2 evaluation scripts tests
```
