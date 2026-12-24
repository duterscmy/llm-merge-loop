# 先剪宽度再 loop：没人做过，证据偏冷

调研日期 2026-12-09。背景调研见 [05-survey-dense-to-loop.md](05-survey-dense-to-loop.md)，本文不重复其中 RRT、Concertina、DeltaLLM、No Free Loop、UpLoop、LoopUS 等工作的细节。

**截至 2026-12-09 的检索里，没有找到任何工作先对预训练 LLM 做宽度方向的剪枝再把它做成 loop。** 这里的宽度剪枝包括 hidden/FFN 通道、注意力头、MoE 专家，也包括非结构化或 N:M 稀疏化；先后顺序和联合做都没有找到。已发表的"剪枝 + loop"正面结果剪的都是**整层，也就是深度**。最接近的是 RR-VLM（2610.22075）：在 TinyLLaVA-1.4B 的语言骨干上删掉 6 层，再让一个 8 层块循环 6 遍。0.84B 的 loop 模型得分 **58.13**，高于不 loop 的剪枝模型（**52.41**），也高于用同样数据训练的未剪枝模型（**55.80**）。代价是每 token 要走 56 层，原模型只有 22 层，恢复训练用了 **600 亿 token**。MoE 侧最接近的是 ConMoE：剪掉专家后，空出的位置改用相邻层的专家，但层不重复执行，而且在 Qwen3-30B-A3B 上输给了单纯的专家剪枝。非结构化侧只有 PEMN/PROPETL 这类"一份共享权重、每层不同 mask"的旧思路，没有用在预训练 LLM 上。所以新颖性说得过去，但它和已有工作只差一步重组：一边是 RR-VLM 和 Retrofitted Recurrence 的"剪深度 → loop"，另一边是 Minitron 的"剪宽度 → 蒸馏"。审稿人会要求同参数、同 FLOPs 两种对照都赢。证据整体偏冷，原因有三。第一，缩放律显示 loop 替代的是深度而不是宽度。第二，loop 不增加知识容量，而宽度剪枝删掉的恰好是 FFN 里存的知识。第三，在团队用过的约 50 万 token 预算下，No Free Loop 和团队自己的实验都显示 loop 没有收益。更麻烦的是，宽度剪枝会改动每一层，"只训练被合并层"的轻量设定在这里根本用不上。支持的一面也存在：重蒸馏之后，宽度剪枝比深度剪枝保留更多 GSM8K（Minitron-4B 是 41.2 对 16.8），而 loop 最能补的正是推理类损失，也就是团队 GSM8K 掉 20 分的那一块。建议先做几个免训练或千万 token 级的判定实验，确认"宽度剪枝 + loop"在 GSM8K 上比同参数的"只剪枝"高出噪声以上，再决定要不要投入十亿 token 级的预算。

## 最接近的工作只剪深度，或只共享不重复执行

把导师的方案拆成三个要素来比：剪的是宽度（或专家、稀疏 mask），剪完之后重复执行层，起点是预训练 checkpoint。下表列出每个最近邻缺哪一个要素。表中"读法"一栏标明了阅读深度，判据见最后一节。

| 工作 | 底座 | 剪掉什么 | loop / 共享方式 | 恢复预算 | 关键结果 | 与导师方案的差距 | 读法 |
|---|---|---|---|---|---|---|---|
| RR-VLM（[2610.22075](https://arxiv.org/html/2610.22075)） | TinyLLaVA-1.4B（22 层 TinyLlama） | 第 4–9 层，**深度** | 4/8/4 结构，8 层块 ×6，线性 adapter | 600 亿 token 文本 KD + VLM 两阶段 | 58.13 vs 只剪枝 52.41 vs 未剪枝 55.80 | 剪深度不剪宽度；VLM；计算约 2.5× | HTML |
| FoldGPT（[2407.00928](https://arxiv.org/abs/2407.00928)） | LLaMA 系 | 整块删除，深度 | 分组共享 + 缩放系数 | 轻量微调 + KD | 自称首个"删块 + 共享"组合 | 无宽度剪枝；冻结主干，在 Concertina 中始终较差 | 片段 |
| Concertina（[2611.18113](https://arxiv.org/html/2611.18113)） | Qwen3-4B/8B | 不剪，相邻层折叠 | 每遍 LoRA + 门控 + 独立 norm | 220 亿 token | 见团队调研 | 明确把宽度剪枝当作**另一种**工作点，不组合 | HTML |
| TinyLoop（[2612.10823](https://arxiv.org/abs/2612.10823)） | DiT-XL/2、JiT、Qwen-Image | 块，深度 | 保留块共享，每块学习 loop 次数 | 中间特征蒸馏 | 参数 −49.6%，FID 2.27→2.76 | 扩散模型；摘要里没有只剪枝的对照 | 摘要 |
| LoopPrune（[2611.22757](https://arxiv.org/abs/2611.22757)） | Looped DiT、SDXSv3 | 共享权重的 30% 结构化 | 顺序相反：**先 loop 后剪** | 教师蒸馏 | 保留 93.14% | 扩散模型；顺序相反 | 摘要 |
| Recursive ViT（[2606.00114](https://arxiv.org/abs/2606.00114)） | ViT（语义通信） | 神经元、注意力头，**宽度** | 递归复用 | 未说明 | 参数 −48.7% | 唯一同时有宽度和递归的，但不是 LLM，也没说从预训练出发 | 摘要 |
| CHERRY（[2606.31796](https://arxiv.org/abs/2606.31796)） | 未说明 | 48 层合并为 6 个块 | 递归复用 + MoEE | 未说明 | 227M ≈ 566M dense 的 loss | 合并不是宽度剪枝；摘要可信度低 | 摘要 |
| ConMoE（[2605.29350](https://arxiv.org/html/2605.29350v1)） | Qwen3-30B-A3B、DS-MoE-16B、OLMoE | 专家，减少 25%/50% | 被剪位置改用相邻层专家，**不重复执行** | 免训练 | Qwen3 50%：0.717 vs 频率剪枝 0.733 | 共享单个专家，不 loop 层 | HTML |
| Loop the Loopies（[2607.16051](https://arxiv.org/html/2607.16051v2)） | Qwen3-30B-A3B 形状 | 设计上把层数减半 | 逐层 loop ×2 | 从头训练 3.5T token | 约 600B token 后超过算力匹配的 30B-A3B | 不用预训练权重，没有剪枝 | HTML（部分） |
| Training-Free Looped Transformers（[2605.23872](https://arxiv.org/html/2605.23872v1)） | Qwen3-30B-A3B 等 MoE | 无 | 推理时循环中间 4 层 | 免训练 | 增益约 +0.2 到 +2.3 | 没有剪枝 | HTML（部分） |
| SlimQwen（[2605.08738](https://arxiv.org/html/2605.08738v1)） | Qwen3-Next-80B-A3B | 深度 + 宽度 + 专家 | 无 | 1200 亿–4000 亿 token | 剪枝初始化 73.45 vs 随机初始化 61.66 | 没有 loop | HTML |
| PEMN / PROPETL / ELSA | 小模型 / PEFT / ViT | mask | 一份权重，每层或每档一个 mask | — | — | 不是预训练 LLM，也不是压缩主干 | 片段 |

### Dense 结构化剪枝：只有深度剪枝接上过 loop

RR-VLM 是目前**唯一一个在同参数量下干净地比较"剪枝 + loop"和"只剪枝"**的工作。它删的是连续 6 层，不动宽度。恢复分三阶段：文本恢复（主实验 600 亿 token，消融 75 亿）、projector 对齐、指令微调。蒸馏损失是 (1−λ)CE + λτ²KL，以未剪枝模型为教师 ([RR-VLM](https://arxiv.org/html/2610.22075))。它的消融有两点对我们直接有用。一是在 56 层的匹配计算下，循环块越大越好：4/8/4 结构得 55.75，6/4/6 只有 52.56。二是训练时固定 r=6，测试时改成 r=5 或 r=8，GQA 都明显下降；训练时随机采样深度，结果就能在 r=2…16 上稳定在 57.8–59.5 ([RR-VLM](https://arxiv.org/html/2610.22075))。FoldGPT 是 LLM 上最早的"删块 + 共享"组合，同样没有宽度剪枝 ([FoldGPT](https://arxiv.org/abs/2407.00928))。另外，"宽度 + 深度"联合剪枝已经有人做过：Sliding Layer Merging 在 Vicuna-7B 上剪 35% 时比 LLM-Pruner 高约 1.65%，MoP 每一步在宽度剪枝和删层之间二选一。但两者都**不重复执行**层 ([Sliding Layer Merging](https://arxiv.org/html/2502.19159v4); [MoP](https://arxiv.org/html/2602.06127v2))。

Concertina 对宽度剪枝的态度值得写进论文的定位段。它说折叠"保留教师的前向 FLOPs 和 KV cache，而不是像宽度或深度剪枝那样减少它们"，并且只和 RRT、FoldGPT、截断的 dense 模型这些深度方向的方法比 ([Concertina](https://arxiv.org/html/2611.18113))。换句话说，最强的直接竞争者自己就把"宽度剪枝"和"loop"看成两个不同的工作点，**没有人测过两者叠加的效果**。Minitron、Sheared-LLaMA、MoDeGPT、ReCal 这些主流宽度剪枝论文也都没有加递归，也没有和 loop 模型对比 ([Minitron in Practice](https://arxiv.org/html/2408.11796v4); [MoDeGPT](https://arxiv.org/html/2408.09632v5); [ReCal](https://arxiv.org/html/2610.11332))。

### MoE：专家粒度的跨层共享已经很拥挤，但没人剪了再 loop

在 MoE 上，"剪专家再跨层共享"已经有人在**专家粒度**上做。ConMoE 保留一部分预训练专家作为原型，把每个专家位置映射到某个原型，原型可以来自相邻层。在共享范围 1/2/4 层内效果相近，扩大到 8/16 层后所有任务都下降。Qwen3 中 50.4% 的路由专家在 4 层范围内能找到别层的最近邻。但在 Qwen3-30B-A3B 上，它在 25% 和 50% 压缩下都**略输给频率剪枝**（0.751 对 0.754，0.717 对 0.733）([ConMoE](https://arxiv.org/html/2605.29350v1))。Tying the Loop 在相邻层间共享专家参数，同时保留每层自己的路由和注意力，声称内存约减半、几乎不掉点，但摘要没有说是否从预训练 checkpoint 转换 ([Tying the Loop](https://arxiv.org/abs/2606.16825))。MoUE 把一个专家池复用到所有层，渐进转换现有 checkpoint 能提升最多 4.2%，不过它的目标是在固定预算下扩大虚拟宽度，不是压缩 ([MoUE](https://arxiv.org/abs/2603.04971))。真正"重复执行层"的 looped MoE（Loop the Loopies、Foil、LOOM、LoopMoE）从摘要看都是从头预训练 ([Loop the Loopies](https://arxiv.org/html/2607.16051v2); [Foil](https://arxiv.org/abs/2609.35751); [LOOM](https://arxiv.org/abs/2610.01153))。唯一在已训练好的 MoE 上 loop 的工作是推理时免训练循环，它不剪枝，增益也很小 ([Training-Free Looped](https://arxiv.org/html/2605.23872v1))。所以"拿一个训练好的 MoE，剪掉专家、专家宽度或层，再重复执行共享层"这个组合目前没人做。不过 2026 年 6–11 月这个方向新论文很密集，投稿前必须重新检索。

### 非结构化与 N:M：没有任何稀疏化后 loop 的 LLM 工作

没有找到用 SparseGPT、Wanda 或 N:M 稀疏化后再 loop 或共享层的 LLM 工作。也没有工作用**每遍不同的稀疏 mask 或稀疏增量**代替 RRT 的每遍 LoRA。"一份共享权重配多个 mask"的想法只在旧的非 LLM 场景出现过。PEMN 把一份**随机**权重原型复用到所有层，每层学一个二值 mask ([PEMN](https://arxiv.org/pdf/2210.06699))。PROPETL 在多层之间共享一个 PEFT 模块，每层用 mask 选出不同子网络 ([PROPETL](https://arxiv.org/abs/2305.17682v2))。ELSA 在一份 ViT 权重上嵌套多档 N:M mask，但它共享的是不同稀疏度档位，不是不同层 ([ELSA](https://arxiv.org/pdf/2409.09708))。在 looped 模型上剪共享权重的只有 LoopPrune（扩散模型，结构化）。它指出通道重要性必须在所有循环位置上汇总，只看单遍会漏掉某个通道在其他遍里的作用 ([LoopPrune](https://arxiv.org/abs/2611.22757))。looped LM 的其他压缩工作基本都是量化。

### 检索覆盖面的局限

上面"没人做过"的判断有四个已知漏洞。第一，awesome-loop 列表（约 350 篇）只读了约 78%，最后约 5.8 万字符没读 ([awesome-loop](https://github.com/sjy1203/awesome-loop))。第二，没有检索 OpenReview 上的 ICLR 2027 投稿，也没有在 Google Scholar 上查 RRT、Minitron、LLM-Pruner、SliceGPT 的被引列表。第三，Foil、LOOM、LoopMoE、Expert Tying、MoRE 都没读全文，不能排除其中某篇附带了"从预训练 MoE 初始化"的实验。第四，TinyLoop、LoopPrune、CHERRY、Recursive ViT 只读了摘要，不能确认其中有没有隐藏的宽度剪枝或只剪枝的对照。

## 支持的证据：剪枝初始化加 loop，在大预算下赢过只剪枝

最直接的正面证据是 RR-VLM。在同样的 0.84B 参数下，loop 比只剪枝高 **5.7 分**，还超过了用同样数据训练的未剪枝 1.10B 模型。语言骨干参数少 23.3% ([RR-VLM](https://arxiv.org/html/2610.22075))。TinyLoop 在扩散模型上给出了同方向的结果：删一半参数后，FID 从 2.27 只升到 2.76 ([TinyLoop](https://arxiv.org/abs/2612.10823))。从头训练的缩放律也支持"压缩约 25% 再 loop 两遍"这个目标。Truncate-or-Not 用约 600 组实验发现，在模型大小可自由选择时，"两遍完全训练的 loop"是最优的 looped 配置，比算力最优的非 loop 模型少约 27% 非嵌入参数，训练算力只多 8%，验证 loss 却更低 ([Truncate or Not](https://arxiv.org/abs/2610.26030))。

这些研究也给出了 loop 值多少参数的量化估计。iso-depth 缩放律用 116 组预训练拟合出 φ=0.46：循环 r 遍的共享块大约相当于 r^0.46 个独立块。**跑两遍约等于 1.37 层，跑四遍约等于 1.89 层** ([iso-depth law](https://arxiv.org/html/2604.21106v3))。loop 的价值不是零，但远低于"多一层就多一层"。加 hyperconnection 能把 φ 提到 0.65，每遍 LoRA 也会提高它，所以 Concertina 那一套每遍修正组件很可能就是在抬高 φ ([iso-depth law](https://arxiv.org/html/2604.21106v3); [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325))。

导师方案选宽度而不是深度，也有道理：**宽度剪枝本身就是比深度剪枝更好的起点，尤其在生成任务上。** Minitron 在 Llama-3.1-8B 上把两种剪法都剪到 4.5B，用同样 940 亿 token 蒸馏。宽度版 GSM8K **41.2**，深度版 **16.8**，教师 48.6；MMLU、ARC-C、HellaSwag 等也全是宽度版更好 ([Minitron in Practice](https://arxiv.org/html/2408.11796v4))。Qwen3-32B → 3.4B 的结构搜索也选了"只剪宽度、保留全部 64 层" ([Qwen3-32B→3.4B](https://arxiv.org/html/2605.28207))。层剪枝对推理链的破坏有专门的研究：Qwen3-8B 删掉很少几层就可能破坏顺序式 test-time scaling，模型陷入重复推导，少量微调也修不好；10–20% 的非结构化剪枝则基本不伤推理 ([Fewer Layers Break Chains](https://arxiv.org/pdf/2510.22228); [Pruning for TTS](https://arxiv.org/pdf/2604.25098))。这给出一个可检验的机制假说：团队之前"合并层 + loop ≈ 删层"，可能是因为删层丢掉的是**某一段不可替代的计算**，用相邻层重复执行补不回来；宽度剪枝则保留了每一层的不同计算，只是秩更低，在此之上 loop 增加的是真正的额外深度。

最后，loop 最擅长补的正好是团队最痛的地方。Saunshi 等人在合成推理任务上发现，"k 层循环 L 遍"几乎等于 kL 层的非 loop 模型，并且"很多推理问题需要深度而不一定需要参数" ([Saunshi et al.](https://arxiv.org/abs/2502.17416))。Ouro 发现 loop 不增加知识存储，但"大幅增强知识运用" ([Ouro](https://arxiv.org/html/2510.25741v1))。团队观察到的是 Commonsense 只掉 1.3 分、GSM8K 掉 20 分，掉点集中在 loop 理论上能补的推理类任务。

## 反对的证据：loop 补的是深度，宽度剪枝删掉的是宽度和知识

### 机制上的错配

最强的反对证据来自缩放律本身：**算力最优的 looped 模型比非 loop 模型更宽，而不是更窄。** iso-depth 论文明确写道，尽管唯一参数更少，算力最优的 looped 模型偏好更大的宽度；r=4 外推时的差距有一部分就来自"宽度次优的惩罚" ([iso-depth law](https://arxiv.org/html/2604.21106v3))。找到的唯一"变窄 + loop"正面结果是 SMELT。它把 hidden 维度缩窄、中间 50% 的层 loop 两遍，同时**增加专家数把总参数补回去**，在 FLOPs、参数和 KV cache 都匹配的条件下，四个尺度上都赢 ([SMELT](https://arxiv.org/html/2609.01343v1))。也就是说，"窄 + loop"能赢，是因为参数换了个地方放回去了，而导师的方案正是要把参数拿掉。从机制上说，loop 反复施加的是同一组 d 维映射，增加的是串行深度。它不能扩大残差流维度、注意力头数或 FFN 的键值记忆，而这些恰好是宽度剪枝删掉的东西。Ouro 测得 looped 和非 looped 模型的知识容量都约为 **2 bits/参数** ([Ouro](https://arxiv.org/html/2510.25741v1))。由此可以预期：宽度剪枝造成的知识类和选择题损失，loop 基本补不回来；多步推理的损失可能补回一部分。这是推断，还没有人在宽度剪枝模型上验证过。

宽度剪枝在小预算下对数学尤其不友好，这和"loop 补推理"的期望相互抵消。Llama-3.2-3B 只把 MLP 剪掉约 10%、不做恢复，GSM8K 就从 0.268 掉到 0.142，MMLU 从 0.561 掉到 0.433 ([Llama-3.2 width pruning](https://arxiv.org/html/2512.22671))。ReCal 在 Qwen3-8B 上剪约 25% 的 FFN 通道，再做 SFT 和 200 步 on-policy 蒸馏，AIME 从 61.4 掉到 14.0（Minitron 激活准则）到 48.5（Wanda-sp + ReCal）([ReCal](https://arxiv.org/html/2610.11332))。这组数据还说明一点：**在小预算下，剪枝准则的选择比在大预算下重要得多。** Minitron 的激活准则在 940 亿 token 蒸馏下表现很好，但在 ReCal 的轻量恢复下是最差的，Wanda-sp、FLAP 这类准则好得多。也有不同意见：一篇 DLR 硕士论文在 Qwen3-8B 上发现宽度剪枝导致困惑度突增和输出漂移，深度剪枝的退化反而更平缓。但只读到了摘要片段，恢复设置不明 ([Munde thesis](https://elib.dlr.de/228756/1/Aniket_Munde_Masters_Thesis.pdf))。

### 预算：所有正面结果都在十亿 token 以上

所有"剪枝 + loop"的正面结果都用了几十亿到几百亿 token：RR-VLM 主实验 600 亿、消融 75 亿 ([RR-VLM](https://arxiv.org/html/2610.22075))，SlimQwen 多轴剪枝 1200 亿–4000 亿，最后恢复到教师的约 86.5% ([SlimQwen](https://arxiv.org/html/2605.08738v1))。宽度剪枝本身要接近教师，也要 500 亿–4000 亿 token 的蒸馏 ([Minitron in Practice](https://arxiv.org/html/2408.11796v4))。免训练的宽度剪枝里最好的 MoDeGPT，在 LLaMA-2-7B 上剪 30% 也只保留约 88% 的 zero-shot 平均分（60.78 对 69.00）([MoDeGPT](https://arxiv.org/html/2408.09632v5))。团队调研中的 No Free Loop 已经显示，Qwen3-8B 用 3300 万 token 做 loop 转换，与对照相差不到 1 分。团队自己在约 50 万 token 下也得到了 loop 与删层持平的结果。还有一个容易被忽略的工程问题：**宽度剪枝会改动每一层**，所以团队过去"只训练被合并的 3 层"的轻量设定完全用不上，恢复至少要在所有层上加 LoRA，或者训练全部参数。这会把可训练范围和预算同时推高，"轻量"这个卖点要重新论证。

### 部署成本：只在内存受限时划算

如果 loop 的次数设成把 FLOPs 补回原模型的水平，那么相对原模型，**省下的只有权重内存**。计算量和串行深度不变，KV cache 默认也不变，因为每一遍都有自己的 KV。Ouro 发现在 prefill 阶段跨遍复用 KV 会让 GSM8K 掉 10 分以上 ([Ouro](https://arxiv.org/html/2510.25741v1))。BeNice! 和 PLT 能共享 KV 或并行化循环，但需要额外训练，并有一定质量代价 ([BeNice!](https://arxiv.org/abs/2610.31633); [PLT](https://arxiv.org/abs/2510.24824v1))。相对同参数的只剪枝模型，loop 版本的 FLOPs 和延迟大约是 R 倍。所以这个方法只在小 batch 解码、端侧部署等内存受限场景才有部署价值。宽度剪枝自身的加速也不如深度剪枝：Minitron-4B 宽度版吞吐 1.7–1.8×，深度版 2.7× ([Minitron in Practice](https://arxiv.org/html/2408.11796v4))。论文要讲成"省参数、省显存"，不能讲成"省延迟"。

### MoE 和非结构化各有额外的问题

MoE 方案面临三个具体风险。第一，ConMoE 在 Qwen3-30B-A3B 上跨层复用专家输给了频率剪枝，这是导师方案在 MoE 上最直接的警示 ([ConMoE](https://arxiv.org/html/2605.29350v1))。第二，重复执行时的路由行为不稳定：每遍重新路由，在免训练设定下会导致"routing thrash"，必须固定每层的门控 ([Training-Free Looped](https://arxiv.org/html/2605.23872v1))；在训练设定下则会塌缩到每遍选同一批专家，需要每遍独立的路由器 ([LOOM](https://arxiv.org/abs/2610.01153))。第三，Loop MoE 缩放律显示稀疏度越高，loop 增益的上限越高、饱和越晚 ([Loop MoE scaling](https://arxiv.org/html/2609.40316v1))。剪专家会降低总参数与激活参数之比，相当于压低了 loop 的上限。但同一篇论文也发现，在固定算力、内存很紧时，更少专家加 R=2 的配置更优。所以这一条是双向的，取决于部署时内存是不是瓶颈。剪枝准则方面，REAP 认为生成任务上剪枝优于合并，因为合并会抹掉路由器依输入变化的控制。在 Qwen3-30B-A3B 上剪掉 50% 专家，代码只掉 0.017，选择题却从 0.721 掉到 0.503 ([REAP](https://arxiv.org/html/2510.13999v2))。

非结构化方案的根本问题是：**剪枝不减 FLOPs，loop 又加 FLOPs，所以它只能讲参数量，讲不了部署收益。** 在 GPU 上只有 2:4 有加速，单独使用约 1.1–1.3×；其他模式在 vLLM 和 TensorRT-LLM 里都按 dense 处理 ([Neural Magic blog](https://gwern.net/doc/www/neuralmagic.com/0d229ec048dd50b0ffc07138ea5ea91e38cc62b8.html); [Sparse-Marlin](https://arxiv.org/html/2408.11743v1))。另外，50% 非结构化在 7–8B 上已经接近无损，留给 loop 补救的空间很小。LLaMA-7B 用 Wanda 剪 50%，PPL 7.26，dense 是 5.68 ([OWL](https://arxiv.org/html/2310.05175))。剪到 70% 又会崩：LLaMA-2-7B 用 Wanda 剪 70%，PPL 57.10 ([OWL](https://arxiv.org/html/2310.05175))；Llama-3.x 更脆，Llama-3.1-8B 用 Wanda 剪 60% PPL 就到 21.94 ([SparseSwaps](https://arxiv.org/html/2512.10922))。2:4 用学习的 mask 或 130 亿 token 稀疏 KD 能接近无损：MaskLLM 的 PPL 是 6.72 对 dense 的 5.12，Sparse-Llama-3.1-8B-2of4 的恢复率约 98% ([MaskLLM](https://arxiv.org/abs/2409.17481); [Sparse-Llama-3.1-8B-2of4](https://huggingface.co/RedHatAI/Sparse-Llama-3.1-8B-2of4))。因此，"非结构化剪枝再 loop"如果只是给同一份稀疏权重多跑几遍，很难讲出好故事。值得做的变体是把 **mask 当作每遍的差异化手段**，见下一节。

## 实验设计：先用便宜的判定实验排除坏情况，再加预算

### 把导师方案落成三个可检验的版本

"先剪枝再 loop 来恢复性能"有两种读法，先要选定。第一种是 **iso-FLOP 读法**：剪掉一部分宽度，省下的 FLOPs 用 loop 花回去，得到参数更少、FLOPs 与原模型相同的模型。比如每层宽度剪 25%，再让约 1/3 的层跑两遍，0.75 × (1 + 1/3) ≈ 1，FLOPs 大致回到原模型（不计嵌入，属估算）。第二种是**双重压缩读法**：宽度剪完再做 Concertina 式的相邻层折叠，参数进一步减少，FLOPs 低于原模型。第一种才符合"用 loop 恢复性能"的本意，建议作为主线。第二种本质是在剪过的模型上再做一次 Concertina，新颖性较低。

据此落成三个版本。**W 版（dense 宽度剪枝）**：用 Wanda-sp 或 FLAP 准则做全局一致的 hidden/FFN/head 剪枝，再 loop 中间的一段层。选这两种准则是因为它们在小预算下明显优于 Minitron 激活准则 ([ReCal](https://arxiv.org/html/2610.11332))。loop 段配上 Concertina 的每遍 LoRA、门控和独立 RMSNorm。按照 RR-VLM 的消融，循环块要尽量大，而且训练时随机采样深度，以免测试时偏离训练深度就崩。**U 版（N:M mask）**：把相邻两层配对，共享一份稠密权重，每一遍用不同的 2:4 mask，也就是用 mask 代替 RRT 的每遍 LoRA。每遍的额外存储约每权重 1 bit，也保住了 2:4 kernel。这是检索中找不到先例、也最有新意的一个版本（推断）。需要注意，mask 只能把共享权重的元素置零，单靠 mask 去逼近"第二层的权重"能力有限，很可能还要配逐通道缩放或小秩 LoRA。**M 版（MoE）**：在 Qwen3-30B-A3B 上用 REAP 剪掉 25% 专家，再 loop 相邻的若干层。专家和路由器共享，注意力每遍解开或用 LoRA 放松，这是 Foil 的建议 ([Foil](https://arxiv.org/abs/2609.35751))。路由要么固定每层的门控，要么每遍一个独立路由器。

### 基线和必须匹配的量

核心对照要在**同参数**和**同 FLOPs** 两个视角下都报告。所有训练过的对照必须用相同的恢复 token 数和相同的可训练参数范围，否则 loop 的增益可能只是多训练了一些容量。

| 编号 | 对照 | 作用 | 参数 | FLOPs |
|---|---|---|---|---|
| B0 | 原始 dense 模型 | 上限；同 FLOPs 对照 | 100% | 1× |
| B1 | 只做宽度剪枝（同准则、同预算恢复） | **最关键的同参数对照**；loop 必须赢它 | 同 W 版 | 约 0.75× |
| B2 | 只删层（ShortGPT 式） | 团队已有的起点 | 同 W 版 | 约 0.75× |
| B3 | 删层 + loop（RR-VLM / Retrofitted Recurrence 式，即团队之前的做法） | 检验宽度剪枝是否比深度剪枝更适合 loop | 同 W 版 | 约 1× |
| B4 | Concertina 式相邻层折叠，不剪枝 | 最强的直接竞争者 | 同 W 版 | 1× |
| B5 | 宽度剪枝模型的免训练 loop | 区分"loop 本身的作用"和"训练的作用" | 同 W 版 | 约 1× |
| B6（M 版） | REAP 只剪专家；ConMoE；推理时免训练 loop 的未剪枝 MoE | MoE 侧的同参数和不剪枝对照 | — | — |
| B7（U 版） | 同参数的 2:4 MaskLLM / Wanda 稀疏模型 | 检验"每遍 mask"是否优于直接稀疏 | — | — |

评估以生成任务为主，PPL 和选择题为辅，原因见团队调研。为了直接检验"loop 补推理、不补知识"这个预测，建议成对报告：推理类用 GSM8K、MATH、BBH，代码类用 HumanEval，知识类用 MMLU、TriviaQA。如果 W 版只在推理类上追回差距、在知识类上不追回，那就是一个比"平均分涨了"更有说服力的机制性结果。部署侧要同时报告存储参数、每 token FLOPs、KV cache 大小，以及 batch=1 和大 batch 下的实测吞吐。

### 预算阶梯和止损条件

建议分三档，每一档都设止损条件。**第 0 档（免训练）**：用 Wanda-sp 把 Qwen3-8B 的宽度剪 25%，对中间一段层做免训练 loop（门控初值取小），对比 B1 的免训练版本在 GSM8K 上的差。U 版同理，先画出"每遍 mask"相对"单一稀疏权重"的重建误差曲线。这一档只花推理算力，用来排除方向性错误。**第 1 档（约 3000 万 token，所有层 LoRA）**：对齐 DeltaLLM 和 No Free Loop 的预算，比较 W 版、B1、B2、B3。如果 W 版在 GSM8K 上比 B1 的优势在 3 个种子下不超过噪声，就**停止 dense 宽度路线**。这正是 No Free Loop 在 Qwen3-8B 上得到的结论 ([No Free Loop](https://arxiv.org/abs/2610.42030))。**第 2 档（2 亿–20 亿 token，全参数）**：对齐 Concertina 的消融预算，加入 B4，并报告 RR-VLM 式的随机深度训练。压缩率至少到 25%。团队调研已经指出，折叠相对剪枝的优势只在大压缩率下才出现。

还有两个容易出错的实现细节。第一，hidden 维度剪枝必须在所有层使用同一组保留索引，Minitron 就是全局一致的。如果要把相邻两层折叠到一份权重，两层 FFN 各自剪掉的通道集合也必须对齐，否则共享无从谈起。第二，如果改成"先 loop 后剪"的顺序，通道重要性要在所有循环位置上汇总，这是 LoopPrune 的结论 ([LoopPrune](https://arxiv.org/abs/2611.22757))。把剪枝和 loop 的先后顺序本身作为一个消融轴，成本很低，也能回应审稿人"为什么是这个顺序"的问题。

## 来源阅读深度与需要核对 PDF 的数字

本报告依据的四份调研笔记对来源的阅读深度不同。**读过 HTML 全文的**有：RR-VLM、ConMoE、REAP、SlimQwen、Minitron in Practice（2408.11796）、MoDeGPT、ReCal、Llama-3.2 宽度剪枝（2512.22671）、OWL、SparseSwaps、iso-depth 缩放律、Loop MoE 缩放律、SMELT、Ouro、Concertina，以及部分读过的 Loop the Loopies、Training-Free Looped Transformers、Qwen3-32B→3.4B（2605.28207）。这些全文都是经过一个会做摘要的抓取工具读取的，长页面通常只覆盖前约 10 万字符，附录数字可能缺失。**只读过摘要的**有：TinyLoop、LoopPrune、Recursive ViT、CHERRY、Tying the Loop、MoUE、Foil、LOOM、Truncate-or-Not、How to Loop Your Transformer、BeNice!、MaskLLM、Saunshi et al.、Minitron 原文（2407.14679）。**只看到搜索片段或二手概述的**有：FoldGPT、PEMN、PROPETL、ELSA、Sliding Layer Merging、MoP、DeltaLLM 的细节、RRT 的 iso-FLOP 结论、PLT、"When Fewer Layers Break More Chains"、TTS 剪枝研究、DLR 硕士论文、Sub-MoE、OMP-MoE、MoRA、PRIME 等。LLM-Pruner、SliceGPT、FLAP、SparseGPT、Wanda、NAEE、MC-SMoE、HC-SMoE、MoEUT、SUT、MoR 的描述来自背景知识，本次没有抓取，所以正文没有引用它们的具体数字。

下列数字在写进论文前必须对照 PDF 核实。

| 数字 | 来源 | 问题 |
|---|---|---|
| 58.13 / 52.41 / 55.80，以及消融的 55.75 / 54.15 / 52.56 | RR-VLM | 经摘要式抓取得到；另一份笔记只读了摘要，引用了二手站点的同一组数字 |
| GSM8K 41.2 对 16.8，吞吐 1.7× / 1.8× 对 2.7× | Minitron in Practice | 吞吐在第 6 节和别处不一致（1.7 对 1.8） |
| MN-Minitron 教师 GSM8K 56.4 | 同上 | 正文另处写 55.7（12B-FT 的值） |
| 吞吐"up to 46%"对"58% at 50%" | MoDeGPT | 摘要和 4.4 节矛盾 |
| φ=0.46，以及每档 loop 的 nats 差 | iso-depth law | 附录 H 的下游结论来自抓取工具的摘要 |
| AIME 14.0 / 41.7 / 48.5 等 | ReCal | 全文经摘要抓取 |
| ConMoE 各配置的平均分 | ConMoE | 一份笔记读的是 HTML，另一份标为片段，以 HTML 为准但仍需核对 |
| Qwen3-30B-A3B 50% 的平均分 0.597 或 0.643 | OMP-MoE | 片段里给出了两个不同的数，正文未引用 |
| MMLU、GSM8K 的逐项数字 | Sparse-Llama-3.1-8B-2of4 | 片段内容错乱，正文只引用了平均恢复率 |
| AIME 对比 | Loop the Loopies | 抓取摘要自相矛盾，正文未引用 |
| 预训练 token 数 | Sheared-LLaMA | 约 500 亿是根据 README 超参数推算的，不是论文原文 |
| 整体可信度 | CHERRY | 摘要风格异常（元认知、韩国排行榜等说法），不要作为证据引用 |

## 结论

真正的空白比"剪枝后 loop"这个说法更窄，也更尖锐：**剪掉宽度之后，loop 能不能把宽度换回来？** 现有证据的倾向是不能完全换回来。loop 换的是深度，宽度只能靠别处补参数来恢复，SMELT 补的是专家，Concertina 和 RRT 补的是每遍 LoRA。所以导师方案能成立的版本，几乎一定要带每遍的差异化参数。这样一来，它和 Concertina 的区别就从"剪不剪枝"变成了"在哪里删参数、在哪里补回参数"。这个问题本身可以写成一篇有价值的分析型论文：在同参数、同 FLOPs 下比较"删层 + loop""删宽度 + loop""折叠 + 每遍修正"，再用"推理追回、知识不追回"这一对可证伪的预测来检验 loop 到底在补什么。即使结论是负面的，在 No Free Loop 之后，它也是 A 类（减参数）里缺的那块对照。

如果只能押一个方向，U 版（一份共享稠密权重加每遍不同的 2:4 mask）是唯一在检索中完全找不到先例、同时保住 GPU 加速路径的设计，值得先做第 0 档的免训练重建实验。dense 宽度剪枝版本则应该把第 1 档作为硬性止损点：在约 3000 万 token、所有层 LoRA 的预算下，如果它连同参数的只剪枝模型都赢不了，就没有理由相信更大的预算会改变方向。团队过去的结果和 No Free Loop 都说明，在这个预算区间，架构改动本身很少决定成败。
