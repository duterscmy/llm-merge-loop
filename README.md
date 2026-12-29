# llm-merge-loop

循环（looped）语言模型相关的三个项目。文档都在 `docs/` 下，按项目分目录，目录内按阅读顺序编号。
代码在 `experiments/`，Slurm 脚本在 `scripts/slurm/`，原始结果（JSON、日志）在 `results/`。

## 1. Ouro 预算控制：循环模型的深度与推理长度（当前主线，2026-12-16 起）

在 Ouro-1.4B-Thinking 上，给定推理算力预算（总循环轮数），学习每个词元循环几轮、推理写多长。

| 文件 | 类别 | 内容 |
|---|---|---|
| [01-proposal.md](docs/ouro-budget/01-proposal.md) | proposal | Think Deeper or Think Longer?（导师的研究计划） |
| [02-motivation.md](docs/ouro-budget/02-motivation.md) | motivation | 动机实验：Ouro 2/3/4 轮与 Qwen3-1.7B，不限预算到 32k 词元（2026-12-24） |
| [03-pilot-no-training.md](docs/ouro-budget/03-pilot-no-training.md) | 小规模实验，不训练 | 实验一、二、三、七、九：固定轮数、按题/按词元选轮数、难题摸底、熵规则（含九个实验的总结论） |
| [04-pilot-training-and-rl.md](docs/ouro-budget/04-pilot-training-and-rl.md) | 小规模实验，训练（含 RL） | 实验四、五、六、八：蒸馏、写完训练、GSM8K/MATH 上的预算 RL、RL 控制器 |
| [05-data-survey.md](docs/ouro-budget/05-data-survey.md) | 数据调研 | 预算 RL 用什么训练和评测数据（2026-12-21） |
| [06-plan.md](docs/ouro-budget/06-plan.md) | 计划 | 现状、论文定位、后续计划、评估协议（2026-12-22） |
| [07-main-setup-and-baselines.md](docs/ouro-budget/07-main-setup-and-baselines.md) | 正式实验，无 RL | Zenith 环境、DAPO 训练数据、原模型完整测试集基线、代码检查 |
| [08-main-rl-results.md](docs/ouro-budget/08-main-rl-results.md) | 正式实验，RL | 预算 4096 与 16384 的动态深度预算 RL 结果（2026-12-23 起，进行中） |
| [09-status-for-paper.md](docs/ouro-budget/09-status-for-paper.md) | 现状总结 | 供评估能否写论文：方法、站得住和站不住的结果、缺口、可能的故事（2026-12-26） |
| [10-paper-plan.md](docs/ouro-budget/10-paper-plan.md) | 论文计划 | introduction 草稿与证据/缺口、待核对数字的核对表、motivation 分析 M1–M6 与 main 实验 E1–E10 的方案和算力（2026-12-27） |
| [11-cost-accounting.md](docs/ouro-budget/11-cost-accounting.md) | 成本口径 | 串行轮数 S 和 batch 1 延迟 L（12-28 起不报总计算量）；已有正确率放到真实成本上；测速方案（2026-12-27） |
| [12-migration-arrhenius.md](docs/ouro-budget/12-migration-arrhenius.md) | 迁移 | Zenith 宕机，4096 作业迁到 Arrhenius：作业清单、环境、模型、结果带回（2026-12-28） |
| [13-findings-evidence.md](docs/ouro-budget/13-findings-evidence.md) | 写论文 | 三个 findings 的证据汇总（数字、区间、来源、状态、待补实验）；M1 等结果出来后在这里更新（2026-12-29 起） |

## 2. Ouro 测试时自适应（另一个 proposal，2026-12 上旬，已结束）

| 文件 | 类别 | 内容 |
|---|---|---|
| [01-proposal.md](docs/ouro-tta/01-proposal.md) | proposal | Test-Time Adaptation of Recurrent Dynamics |
| [02-results.md](docs/ouro-tta/02-results.md) | 实验 | 按输入调循环动态没有空间；逐词元选轮数有空间但收益是少算 |

## 3. 剪枝 / 合并后再循环：dense 转 loop（2026-10 至 12 月中，已结束）

| 文件 | 类别 | 内容 |
|---|---|---|
| [01-handoff-come-loop.md](docs/prune-merge-loop/01-handoff-come-loop.md) | 交接说明 | CoMe 合并 + loop 实验交接（原 README） |
| [02-results-come-llama2.md](docs/prune-merge-loop/02-results-come-llama2.md) | 实验 | Llama-2-7B 上 CoMe 合并 + loop + 蒸馏 |
| [03-todo-qwen3.md](docs/prune-merge-loop/03-todo-qwen3.md) | 待办 | Qwen3 恢复实验 TODO |
| [04-results-qwen3-merge-loop.md](docs/prune-merge-loop/04-results-qwen3-merge-loop.md) | 实验 | Qwen3-8B 合并 + loop + 蒸馏 |
| [05-survey-dense-to-loop.md](docs/prune-merge-loop/05-survey-dense-to-loop.md) | 调研 | dense 转 loop 相关工作 |
| [06-results-prune-then-loop.md](docs/prune-merge-loop/06-results-prune-then-loop.md) | 实验 | Qwen3-8B 先剪枝再循环：免训练与蒸馏恢复 |
| [07-survey-prune-width-then-loop.md](docs/prune-merge-loop/07-survey-prune-width-then-loop.md) | 调研 | 先剪宽度再 loop 的相关工作（子调研在 `07-survey-notes/`） |

各实验子目录下的 `results/*/REPORT.md` 是单次运行的原始报告，没有移动。
