# llm-architecture

对比稠密 HySparse2 与全注意力 Transformer。两个模型使用同一份分词结果、文档顺序和验证集。

## 用 uv 准备环境

在仓库根目录运行以下命令。项目使用 Python 3.12，依赖版本由 `uv.lock` 固定。数据处理只需要 CPU。

```bash
uv sync --locked
uv run --locked python scripts/prepare_data.py --help
```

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

### 开发检查

```bash
uv run --locked pytest -q
uv run --locked ruff check scripts tests
uv run --locked ruff format --check scripts tests
```
