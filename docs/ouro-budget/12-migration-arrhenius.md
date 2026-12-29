# Ouro 预算实验 · 迁移到 EuroHPC Arrhenius（2026-12-28）

> **2026-12-29：用户决定不迁移。** Zenith 的 mi355x 分区（p129 账户）部分恢复，下面的作业已全部在 Zenith 重新提交，优先用 p129，p130 也可以用。
> 本文件只保留备查；`scripts/arrhenius/` 未使用，三个私有 HF 仓库仍在。

Zenith 的两个 MI355X 分区自 2026-12-24 约 22:00 起宕机，短期内不会修复。4096 相关的作业全部迁到 Arrhenius；
16k 的评估依赖 RDS 上的 16k checkpoint，留在 Zenith。

## 1. 处理结果

| 作业 | 处理 |
|---|---|
| 16k warm 第 150 步第一组竞赛题部分（42785564） | **保留在 Zenith**，等恢复 |
| E1：预算对齐的固定 2 轮 RL 完整测试（42788595/6） | 已取消，迁移 |
| E1b：测试集阈值曲线，22 个（42925308–42925329） | 已取消，迁移 |
| 测速：深度生成 + 计时（42925330–42925333） | 已取消，迁移 |
| E3：2k / 8k 预算曲线，12 个（42925494–42925505） | 已取消，迁移 |
| E6：长度惩罚 RL 训练（42925506）及其 watcher | 已取消，watcher 已停，迁移 |

## 2. 在 Arrhenius 上要跑的

命令清单由 `scripts/arrhenius/jobs.sh` 生成（每行：组、GPU 数、MI355X 上的预计小时、依赖、命令），不绑定调度器：

```bash
MODELS=/path/to/checkpoints OUT=/path/to/outputs KV=55 KVT=40 bash scripts/arrhenius/jobs.sh > jobs.tsv
```

| 组 | 内容 | 作业数 | GPU 小时（MI355X 估计） | 依赖 |
|---|---|---|---|---|
| A0 | **校准**：在新集群重跑 softgate 第 175 步、q 0.2857 的 broad 部分，和 Zenith 结果比 | 1 | 1.5 | — |
| E1 | 固定 2 轮 RL（截断 3400）+ 门，q 0.2857，完整测试 | 2 | 3 | — |
| E1b | 阈值曲线：三个模型 q 0.1 / 0.4 / 0.5，softgate 另加 0.2 和固定 2 轮 | 22 | 33 | — |
| E3 | 三个模型在预算 2048、8192 下加门的完整测试 | 12 | 18 | — |
| LAT1 → LAT2 | 测速：先生成逐词元深度，再计时（所有变体在同一型号 GPU 上） | 2 + 2 | 1 | LAT2 等 LAT1 |
| E6 | 长度惩罚 RL：训练（4 卡）→ 开发集第 100–200 步 → 选步 → 完整测试（加门 / 不加门） | 1 + 5 + 1 + 4 | 28 | 依次 |
| **合计** | | **52** | **约 85** | |

- **A0 先跑。** 换 GPU 后数值细节不同，同样的噪声键也不会得到逐词元相同的推理。A0 的正确率应在 Zenith 结果的区间内；
  如果明显偏离，要先查环境，再跑其余作业。
- **跨集群配对：** 新结果要和 Zenith 上的旧结果（例如 softgate 的 46.3）配对比较。按题配对的 bootstrap 仍然成立，但两边硬件不同会多一点噪声。
  论文里要写明各结果在哪种硬件上得到；如果关键对比的区间刚好贴着 0，考虑在新集群把对照也重跑一遍。
- **测速只在一种硬件上做**，报告 GPU 型号；之前的参考速度（MI355X）不再使用。
- **GPU 显存：** Zenith 的 MI355X 有 288 GB，评估给 KV 留 230 GB、训练留 150 GB。小显存卡要调小 `KV`（评估）和 `KVT`（训练），
  解码批变小，时间会变长；训练可能还要调小 `--batch-tokens`。
- **E6 训练可续跑：** 中断后加 `--start $OUT/lenpen/step-N --first-step N`。

## 3. 环境

- transformers 4.54.1、tokenizers 0.21.4、huggingface_hub 0.34.4（模型自带代码在更新的 transformers 上不能运行）；
- torch（sdpa 注意力），评估判分用的 sympy / math-verify 与 Zenith 容器相同；
- 只用 HF 动态深度解码，不需要 vLLM；
- 数据都在 git 里：`results/ouro-dapo/{mixed-2048,dev}.json`、`results/ouro-controller/data/{competition,broad}.json`、
  `results/ouro-paper/latency-questions-{short,long}.json`。

## 4. 模型

| 本地目录名 | 来源 |
|---|---|
| `base` | 公开仓库 `ByteDance/Ouro-1.4B-Thinking` |
| `fixed2-200` | 私有仓库 `<用户名>/ouro-1.4b-thinking-rl4096-fixed2-step200` |
| `softgate-175` | 私有仓库 `<用户名>/ouro-1.4b-thinking-rl4096-softgate-step175` |
| `fixed2-b3400-200` | 私有仓库 `<用户名>/ouro-1.4b-thinking-rl4096-fixed2-b3400-step200` |

上传脚本 `scripts/arrhenius/hf_push_models.py`：只传 bf16 权重、config、tokenizer 和模型代码，不传 fp32 权重和优化器状态，每个约 2.7 GB；
仓库设为私有。需要 `$HF_HOME/token`（`HF_HOME=/rds/project/rds-ANp1r5rmWwQ/rc-cao1/cache/hf`）。

## 5. 结果带回

把输出目录里的 `eval-*.jsonl` 按原来的布局放回 `results/ouro-rl-4096/test/<名字>/<competition|broad>/<gate|2>/`、
`results/ouro-rl-4096/test-budgets/b<预算>/<模型>/...` 和 `results/ouro-paper/latency-*`，现有分析脚本就能直接读。
