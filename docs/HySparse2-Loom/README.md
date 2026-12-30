# HySparse2-Loom 305M

本实验比较两种层间连接。基线为 [HySparse2 305M](../HySparse2/hysparse2.md) 的四路 `mhc_identity`，实验组使用 Loom 向量流和矩阵记忆。两组共用 [HySparse2 注意力实现](../../HySparse2/attention.py)和[预训练脚本](../../scripts/train.py)。

[运行与恢复](../../README.md#训练-hysparse2-loom) · [模型实现](../../HySparse2-Loom/model.py) · [读写与移位](../../HySparse2-Loom/ports.py) · [按步对齐的比较脚本](../../HySparse2-Loom/compare.py)

## 实验记录

[同类型干扰与随机目标数的键值检索](key-binding/README.md) · [结果图](key-binding/binding.png) · [逐题指标](key-binding/questions.csv) · [配对统计](key-binding/summary.json)

[多目标检索诊断](multitarget/README.md) · [证据和生成对照图](multitarget/diagnosis.png) · [逐题指标](multitarget/questions.csv) · [分任务统计和配对区间](multitarget/summary.json)

[P4 Hybrid Loom 305M 三组训练对比](hybrid-p4/README.md) · [损失与梯度](hybrid-p4/training.png) · [吞吐与显存](hybrid-p4/performance.png) · [逐步指标](hybrid-p4/steps.csv) · [汇总](hybrid-p4/summary.json)

[P3 端口融合与数值一致性](inference-p3/README.md) · [融合收益](inference-p3/gains.png) · [逐卡数据](inference-p3/results.json)

[P1 / P2 双架构 8 卡推理对照](inference-p1-p2/README.md) · [解码曲线](inference-p1-p2/decode.png) · [2K、16K 和六档批量汇总](inference-p1-p2/summary.csv)

[P0 预填充优化与精度复测](prefill-p0/README.md) · [性能曲线](prefill-p0/prefill.png) · [任务耗时对比](prefill-p0/evaluation.png) · [逐卡测量](prefill-p0/prefill.json)

第 67,857 步的同一模型在 16K、每卡 1 条时，预填充吞吐达到原实现的 7.45 倍。缓存 MQAR、RULER、PG-19 的 16K 评测循环分别加速 6.16、2.65、4.03 倍。两种 MQAR 及另外两项任务的 16 份逐样本结果文件均与优化前一致。

[全量训练对比](full-training.md) · [损失曲线](full-convergence.png) · [梯度与吞吐曲线](full-performance.png) · [679 个区间 CSV](full-training.csv) · [训练汇总 JSON](full-training.json)

两组各完成 67,857 步。Loom 沿用原始全局梯度裁剪，末步固定切片验证损失从 2.25294 降至 2.23817，训练吞吐低 0.99%，峰值分配显存低 5.61%。

[最终模型评测与基线对比](evaluation/README.md) · [长上下文曲线](evaluation/context.png) · [配对统计](evaluation/paired.json) · [8 卡复跑命令](../../README.md#复跑-loom-最终模型评测)

在 156,064,037 个目标的完整验证集上，HySparse2 和 Loom 的 PPL 分别为 9.1314、8.9913。报告同时比较分领域 PPL、两种前向模式的 MQAR、RULER、PG-19 及四项零样本选择题。

### 早期实验

[前 100 步对照报告](first-100.md) · [四项训练曲线](first-100.png) · [逐步指标 CSV](first-100.csv) · [汇总 JSON](first-100.json)

第 100 步时，Loom 记录到的训练分配显存峰值低 5.70%，8 卡吞吐低 1.77%，验证损失高 0.1847。训练机定期将后续指标写入运行目录的 `train/comparison.csv` 和 `train/comparison.json`。

[第 301、401 步梯度分析](gradients.md) · [逐层曲线](gradients.png) · [分层 CSV](gradient-layers.csv) · [分参数 CSV](gradient-parameters.csv) · [汇总 JSON](gradient-summary.json)

两次完整批次重放中，嵌入写地址的 128 个偏置分别占梯度平方和的 95.90% 和 90.80%。这组参数已使用 AdamW。第 400 步验证损失为 4.8210，比基线低 0.1762。训练仍在预热期，本次诊断保留原训练配置。

[嵌入写地址偏置清零实验](bias-ablation.md) · [20 步对比曲线](bias-ablation.png) · [配对指标 CSV](bias-ablation.csv) · [实验记录 JSONL](bias-ablation.jsonl)

分别从第 300、400、500 步检查点将 `embed_write.up.bias` 清零并冻结，三个检查点的验证损失均立即上升。梯度最大的参数都转移到第一层注意力输出投影。第 500 步检查点还进行了两组独立的 20 步短跑，结果与正式训练分开记录。

[从头训练 500 步的地址输入归一化实验](address-norm-500.md) · [对比曲线](address-norm-500.png) · [逐步 CSV](address-norm-500.csv) · [汇总 JSON](address-norm-500.json)

只对初始写地址投影的输入做 RMSNorm，保留偏置和其余路径。梯度范数中位数从 7.096 降至 2.267，但第 500 步验证损失从 4.2345 升至 4.5250。额外验证的 10 个切片也都支持原 Loom。该实验开关默认关闭。

[偏置单独裁剪 500 步实验](bias-clip-500.md) · [训练曲线](bias-clip-500.png) · [逐步 CSV](bias-clip-500.csv) · [汇总 JSON](bias-clip-500.json)

保留原 Loom 前向计算，嵌入写地址偏置及其余参数分别按阈值 1.0 裁剪。其余参数的裁剪系数中位数从 0.141 升至 0.485。第 500 步固定切片验证损失低 0.00092，额外 10 个切片的平均损失高 0.00130。

[续训到 2,000 步及预热后稳定性分析](bias-clip-2000.md) · [训练曲线](bias-clip-2000.png) · [逐步 CSV](bias-clip-2000.csv) · [汇总 JSON](bias-clip-2000.json)

预热结束后的 643 步中，原 Loom 与偏置单独裁剪版的平均训练 Loss 分别为 3.15154 和 3.15226，梯度范数中位数为 0.333 和 0.324。两组只触发了 2 次和 3 次裁剪，未出现持续的梯度尖峰。额外 10 个切片中有 4 个支持单独裁剪，平均验证 Loss 低 0.00058。现有结果支持保留原 Loom 的全局裁剪。

## 参数如何对齐

| 配置 | HySparse2 | HySparse2-Loom |
|---|---:|---:|
| 总参数量，嵌入与输出头共享 | 305,380,972 | 305,365,630 |
| 隐藏维度 | 1,024 | 1,024 |
| 查询头 / KV 头 / 头维度 | 8 / 1 / 128 | 8 / 1 / 128 |
| 层数 | 23 | 23 |
| 强制窗口 / 窗口外 Top-K | 128 / 1,024 | 128 / 1,024 |
| 残差状态，按每个 token 计 | 4 × 1,024 | 1,024 + 16 × 128 |
| 前 22 层 SwiGLU 中间维度 | 2,560 | 向量 1,856，记忆 896 |
| 最后一层 SwiGLU 中间维度 | 2,560 | 向量 3,264，无记忆写入 |

新模型少 15,342 个参数，约 0.005%。按 [Loom 论文 §3 和附录 C、D](https://arxiv.org/abs/2611.30634v3) 的设计，记忆槽数取头数的两倍，读写地址的中间维度为 64。最后一层的输出直接进入最终归一化，后续不再读记忆，因此省去该层的写入。调整两条 FFN 的宽度及末层宽度来匹配总参数量。两组的训练 token 预算相同，实际运算量仍可能不同。

## 每一层如何读取和更新记忆

1. **初始化**。词嵌入形成向量 `x`。对嵌入做内容投影，拆为 8 个头，用每个头的写入地址和门值生成矩阵 `M`。每个 token 独立维护一份 16 × 128 的矩阵。
2. **读取**。每个槽用可学习的门在当前位置和前一位置的层输入记忆之间插值，归一化后用于读取。序列起点仅使用当前位置。每个读端口将输入决定的动态地址与可学习的静态地址相加，两者分别有门控。各头分别读取 Q 和本地旁路输出。自解码器每层另读一组共享 K/V。
3. **沿序列做注意力**。自解码器的 5 层滑窗、1 层全注意力、5 层滑窗保持不变。滑窗层的 Q 和 K 中，64 个通道由向量流投影并旋转，其余通道来自矩阵。全注意力和跨解码器沿用原架构的无旋转设置。滑窗和稀疏层保留输出门和注意力 sink。注意力结果和本地旁路相加后，投影回向量流。
4. **跨层共享**。两个跨解码器组从自解码器全注意力层的归一化输入和移位后的记忆各读一组 K/V。每组包含 1 个全注意力锚点和 5 个稀疏层。锚点分块选出窗口外 Top-K。后续层共享组内的 K/V 和索引，用自己的 Q 重算权重。
5. **写回**。对每个头的写地址与门控内容求外积，按头求和。注意力输出和记忆 FFN 分别写入，增量加到原始矩阵上。向量流保留常规残差加法，末端只对向量做 RMSNorm 和词表投影。

读写初始化参考[官方 PyTorch 模型](https://github.com/Caiyun-AI/LoomFormer/blob/eb17636cd6bf82a001c71d7b54ec83ff93924a18/pytorch/loomformer/modeling_loomformer.py)和[训练配置](https://github.com/Caiyun-AI/LoomFormer/blob/eb17636cd6bf82a001c71d7b54ec83ff93924a18/pytorch/training/configs.py)。动态读门初始为 0.05，另乘 0.1。静态门初始为 0.9，除以 0.9 后倍率为 1。写入和移位门初始为 0.1、0.5。仅 V 的静态地址随机初始化。所有门投影权重从零开始。由于采用单 KV 头，V 与 8 个旁路端口没有逐头复制初值。

## 与原论文和基线的差异

- LoomFormer 的横向注意力排除当前位置。本实验保留 HySparse2 包含当前位置的因果掩码、分块选点、MQA 和两级共享，避免同时改变可见位置。模型使用本项目原有的 PyTorch 注意力算子，未移植官方的专用内核。
- 基线能在预填充时省略跨解码器的计算。Loom 每层都要保存上一个 token 的输入记忆。原实现计算整段的 23 层，P0 只计算第 6 层起仍影响缓存的尾部注意力查询，并在记录末层输入记忆后停止。前缀的桥接 KV、投影及 FFN 的计算形状保持不变。增量解码缓存除 HySparse2 的 KV 外，每条序列要保留 23 × 16 × 128 个元素的移位历史。若以 BF16 保存，额外为 92 KiB，与序列长度无关。见[预填充性能对照命令](../../README.md#loom-预填充性能对照)。
- 保留 Muon + AdamW 的分组规则。骨干中所有线性层权重使用 Muon，包括读写投影和门投影。静态地址、偏置、归一化、标量、sink 和共享嵌入使用 AdamW。基线的 mHC 专属参数由 AdamW 管理。
- 本次对比反映连接方式、Q/K/V 生成和 FFN 容量分配共同改变后的效果。两组各使用一个种子，无法单独识别某个门或某条支路的贡献。

## 固定训练条件

两组均从头训练，使用同一份 SmolLM2 分词结果及文档顺序，词表 49,152，种子 42。8 张 A100-SXM4-40GB，BF16，每卡 4 条 2,048 token 的序列，累积 3 次，每步 196,608 个目标。总计 67,857 步、13,341,229,056 个目标。原始设置见[基线训练记录](../HySparse2/hysparse2-full-training.md)。

WSD 预热 1,357 步，峰值学习率 0.001，最后 13,571 步衰减到 0.0001。梯度裁剪阈值为 1.0。每 100 步及末步验证并保存，验证固定取开头 196,608 个目标。该结果与[完整验证集](../HySparse2/evaluation/perplexity.md)的评测范围不同。

数据清单 SHA-256 为 `a6b649f342e53252dbd65f660106d6a6d07ac6f8840a743b3e7a91aa1cffd1a9`。基线训练提交为 `b5528ac`。Loom 由 `ab7aadc` 启动，第 500、2,000 步后分别用 `2602584`、`bbf7658` 恢复，详见[完整版本记录](full-training.json)。各次启动时工作区均干净。
