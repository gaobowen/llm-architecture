# HySparse2 文档索引

[模型实现](../../HySparse2/) · [训练命令](../../README.md#训练-hysparse2) · [全量预训练报告](hysparse2-full-training.md)

## 架构与训练

- [架构设计与实现取舍](hysparse2.md)涵盖层布局、mHC、共享 KV、分块选点和推理缓存。
- [预训练约定](training.md)说明 Muon 与 AdamW 的参数分组、WSD 学习率调度、数据读取和断点恢复。

## 实验记录

| 实验 | 配套资料 |
|---|---|
| [8 卡 5 步训练检查](hysparse2-8gpu-smoke.md) | 初始吞吐、显存和复现命令 |
| [训练吞吐分析](hysparse2-performance.md) | 稀疏注意力反向传播瓶颈与优化前后对比 |
| [微批量测试](hysparse2-micro-batch.md) | 每卡 1 至 6 条序列的吞吐与显存对比 |
| [1,000 步稳定性测试](hysparse2-stability.md) | [训练曲线](hysparse2-stability.png) |
| [305M 全量预训练](hysparse2-full-training.md) | [训练曲线](hysparse2-full-training.png) · [吞吐与显存](hysparse2-full-performance.png) · [分段指标 CSV](hysparse2-full-metrics.csv) |
| [305M 完整验证集与分领域 PPL](evaluation/perplexity.md) | [原始结果 JSON](evaluation/perplexity.json) · [8 卡复现命令](../../README.md#评测完整验证集和分领域-ppl) |
| [305M PG-19 和零样本选择题](evaluation/likelihood.md) | [评测图](evaluation/likelihood.png) · [统计与复核](evaluation/likelihood.json) · [逐书损失](evaluation/pg19-books.csv) · [8 卡复现命令](../../README.md#pg-19-和选择题似然评测) |
| [305M 长距离 MQAR 检索](evaluation/mqar.md) | [命中率与答题曲线](evaluation/mqar.png) · [整段结果](evaluation/mqar.json) · [缓存结果](evaluation/mqar-cached.json) · [8 卡复现命令](../../README.md#mqar-长上下文检索评测) |
| [305M RULER v1 长上下文评测](evaluation/ruler.md) | [13 项任务热力图](evaluation/ruler.png) · [原始汇总](evaluation/ruler.json) · [数据清单](evaluation/ruler-manifest.json) · [8 卡复现命令](../../README.md#ruler-长上下文评测) |
