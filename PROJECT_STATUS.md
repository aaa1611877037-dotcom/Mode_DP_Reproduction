# MODE-DP 论文复现实验 · 项目进度

更新日期 **2026-11-26**（Asia/Hong_Kong）。本报告用于同步项目上下文，依据本地源码、Git 历史与工作区差异、训练日志、实验清单及结果 JSON 整理。当前已完成新划分上的自动加深、三种子同预算剪枝对照、九组基线的统一测试、候选评分诊断、中等规模 MODE 搜索及多种子评分策略的配对试验。

## 1. 项目名称、研究目标和技术路线

仓库为 `MODE-DP-Reproduction`，研究任务是复现 MODE-DP 在 **NEU-CLS 六类钢材表面缺陷分类**上的自动加深与多目标结构化剪枝流程，比较验证误差、测试准确率、Macro F1、参数量和计算量之间的关系。当前实验覆盖论文方法的主要步骤，完成度以本报告中的实际规模与约束为准。

1. **准备数据。** 当前使用 `datasets/NEU-CLS-split-exact-groups-20261121`。共 1,800 张图，训练、验证、测试分别为 1,080、360、360 张，每类分别为 180、60、60 张。六类为 crazing、inclusion、patches、pitted surface、rolled-in scale、scratches。输入经双三次缩放至 299×299、灰度转三通道，训练追加随机水平翻转和 ±10° 旋转，默认批大小 16。
2. **自动加深。** 从随机初始化的 `PaperModeDPNet` 出发，每轮尝试 10 个残差块候选，范围为 4–12 个残差层、8–64 个通道，并随机决定是否下采样。以 SGD 0.001 训练候选，每个候选 5 轮未改进早停，连续两轮未改进停止加深。当前初始拓扑采用 4 个块、每块 4 层、32 通道的实现假设。
3. **结构化剪枝。** 将残差通道依赖映射为二值掩码，实际缩减卷积、BN 和分类器张量。MODE 使用 DE/current/1、交叉和父子支配选择，必要时按非支配排序和拥挤距离截断。目标为验证误差与 FLOPs，按偏好 `[1, 2]` 选 Pareto 膝点。探索分支可用多个训练种子的末轮验证准确率均值评分。
4. **重训练与比较。** 固定膝点和代表性权重后，以 SGD 0.0001 重训练 200 轮，用验证结果固定权重，再统一测测试集。对照包括原始未剪枝父模型、同预算重训练的全通道模型，以及随机初始化的 ResNet-50、MobileNetV3-Large、DenseNet-121。

当前划分的 SHA-256 指纹为 `b48bdd712798921e266bad480786ac668b9e981711e0770412ca145b0feb60cb`。指纹覆盖三个子集的图像路径和文件内容。训练阶段读取测试文件用于来历核验，模型评分使用训练集和验证集。来源见[新划分清单](experiments/paper_mode_dp/seed_42/split_exact_groups_20261121/manifest.json)和[重复图像审计](experiments/paper_mode_dp/seed_42/split_exact_groups_20261121/duplicate_audit.json)。

## 2. 目录结构及模块功能

```text
MODE-DP-Reproduction/
├── models/                 论文导向网络和早期 DynamicResNet50 模型
├── algorithms/             加深搜索、通道依赖、MODE 算子、多种子评分和缓存
├── utils/                  数据加载、训练与验证、划分指纹、原子写入
├── train/                  早期 D-DNN 的候选训练代码
├── tests/                  剪枝、选择、来历校验、恢复和逐样本计数测试
├── datasets/               本地数据，包含原始、分类整理、旧划分和当前划分
├── experiments/
│   ├── paper_mode_dp/
│   │   ├── seed_42/         旧划分的论文导向实验、诊断和数据审计
│   │   └── split_exact_groups_20261121/
│   │       ├── formal_seed_42/                  当前父模型与加深记录
│   │       ├── group_mode_multiseed_2gen_low_20261123/  探索性搜索
│   │       ├── paper_lr_medium_seed42_20261126/  0.01 中等规模搜索与逐代审计
│   │       ├── paper_lr_medium_front_rescore_20261126/  固定前沿的多种子复评
│   │       ├── paper_lr_scoring_pair_20261126/   评分策略配对搜索与膝点复核
│   │       ├── candidate_lr_bn_diagnosis_20261126/  逐轮学习率和 BatchNorm 诊断
│   │       ├── candidate_bn_calibration_order_20261126/  校准批次顺序对照
│   │       ├── candidate_bn_pareto_20261126/     校准前后的排名、前沿和膝点
│   │       ├── knee_retrain_seed72_20261123/      膝点重训练参考组
│   │       ├── knee_retrain_multiseed_20261123/   seed 82、92 重训练
│   │       ├── paired_parent_pruned_20261123/     父模型对照和逐图预测
│   │       └── unpruned_retrain_control_20261126/ 同预算未剪枝训练及配对测试
│   ├── baselines_new_split_20261123/             当前划分的九组基线
│   ├── baseline_pipeline_checks_20261123/        基线短程恢复检查
│   └── resnet50/、mobilenetv3/、densenet121/、deepening/、multiseed/
│                                                历史训练和结果
├── run_*.py、train_*.py    实验入口及顺序队列
├── evaluate_*.py、compare_*.py、diagnose_*.py、validate_*.py
│                            评估、诊断和结果比较
├── README.md               仓库介绍和环境说明
├── EXPERIMENT_SUMMARY.md   实验时间线与原始分析
└── PROJECT_STATUS.md       本次同步报告
```

## 3. 已完成的开发任务和实验

| 阶段 | 已完成的工作 |
| --- | --- |
| 历史复现和对照 | 旧划分上完成三类基线和早期 DynamicResNet50 实验，随后实现独立的论文导向残差网络与自动加深流程。 |
| 数据审计和迁移 | 发现旧划分有一组跨训练与测试集的完全重复图像。构建当前划分，按相同解码 RGB 内容归组。逐文件和逐像素复查均未发现跨子集完全重复。新流程显式传入数据目录并绑定 SHA-256 指纹。 |
| 剪枝搜索实现及诊断 | 实现残差输出组与中间通道的物理剪枝、父子选择、膝点和多种子评分。已进行剪枝率、BatchNorm、学习率、二值映射和重复个体诊断。 |
| 可恢复性 | 自动加深和分组 MODE 支持候选边界恢复。膝点和新基线训练每轮保存状态。短程连续运行与恢复对照覆盖加深、MODE 和 MobileNetV3-Large，保存的指标与权重在对应对照中一致。 |
| 当前划分实验 | seed 42 初始网络第 18 轮早停，最佳验证 88.61%。自动加深评估 5 轮共 50 个候选，接纳 3 个新块，最终父模型最佳验证 98.06%。完成论文学习率预试验、配对低学习率试验和 4 个个体、2 代的探索性多种子搜索。 |
| 中等规模搜索 | seed 42 完成 8 个体、3 代、学习率 0.01 的搜索。按计划在第 3 个候选后暂停并恢复，核验全部 32 个槽位、28 份权重和逐代种群。 |
| 最终权重和对照 | 选中 `g002_i002`，完成短程新种子验证及 72、82、92 三组 200 轮重训练，并与 seed 42 父模型逐样本对照。随后完成同三个种子的未剪枝重训练和配对测试。三种基线各三个种子的最佳权重也已完成同划分测试评估。 |

此阶段新增基线训练及评估、同预算未剪枝重训练与配对测试、逐轮学习率与 BatchNorm 诊断，以及中等规模搜索、前沿复评和评分策略对照。测试覆盖中途验证的随机状态、逐图计数及相关来历校验。2026-11-26 运行单元测试，**24 项通过**。版本变更可通过 `git log --oneline` 查看。完整实验演进见[实验总览](EXPERIMENT_SUMMARY.md)。

## 4. 最新实验结果及性能指标

### 当前划分的测试结果

| 模型 | 重训练种子 | 测试准确率 | Macro F1 | 参数量 | GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未剪枝 D-DNN 父模型（加深 seed 42） | — | 98.61%（355/360） | 0.9861 | 949,091 | 4.6444 |
| 剪枝膝点 `g002_i002` | 72 | 99.44%（358/360） | 0.9944 | 776,174 | 3.7963 |
| 剪枝膝点 `g002_i002` | 82 | 98.61%（355/360） | 0.9861 | 776,174 | 3.7963 |
| 剪枝膝点 `g002_i002` | 92 | 98.89%（356/360） | 0.9889 | 776,174 | 3.7963 |

剪枝模型三种子测试准确率为 **98.98% ± 0.42 个百分点**，Macro F1 为 **0.9898 ± 0.0042**。相对父模型，参数量减少 **18.22%**，FLOPs 减少 **18.26%**。配对比较中，seed 72 纠正父模型 3 个错误且新增 0 个，seed 82 纠正 1 个且新增 1 个，seed 92 纠正 1 个且新增 0 个。差异为净增加 0–3 张正确分类，比较同时包含剪枝和额外重训练。见[测试汇总](experiments/paper_mode_dp/split_exact_groups_20261121/knee_retrain_test_aggregate_20261123.json)、[同划分对照](experiments/paper_mode_dp/split_exact_groups_20261121/paired_parent_pruned_20261123/results.json)和[逐样本预测](experiments/paper_mode_dp/split_exact_groups_20261121/paired_parent_pruned_20261123/predictions.json)。

### 同预算未剪枝与剪枝测试对照

全通道候选 `g000_i000` 与剪枝膝点的起始权重均继承同一父模型，再用 seed 42、SGD 0.0001 微调三轮。随后两组使用相同的三个种子，各重训练 200 轮，按验证准确率和验证损失选定权重。未剪枝组最佳轮次为 166、199、138，验证准确率均为 99.44%（358/360）。两组对应种子在第 200 轮的验证准确率相同（98.89%、99.17%、99.17%）。[未剪枝对照队列](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/progress.json)

| 重训练种子 | 未剪枝测试准确率 | 剪枝测试准确率 | 剪枝组变化 | 仅未剪枝正确 / 仅剪枝正确 |
| --- | ---: | ---: | ---: | ---: |
| 72 | 99.44%（358/360） | 99.44%（358/360） | 0.00 个百分点 | 1 / 1 |
| 82 | 99.72%（359/360） | 98.61%（355/360） | −1.11 个百分点 | 4 / 0 |
| 92 | 99.44%（358/360） | 98.89%（356/360） | −0.56 个百分点 | 2 / 0 |
| 均值 ± 样本标准差 | 99.54% ± 0.16 个百分点 | 98.98% ± 0.42 个百分点 | −0.56 ± 0.56 个百分点 | — |

未剪枝与剪枝组的平均 Macro F1 分别为 **0.9954** 和 **0.9898**。剪枝使参数量从 949,091 降至 776,174（**−18.22%**），FLOPs 从 4.6444 降至 3.7963 GFLOPs（**−18.26%**）。对比固定同一父模型和膝点掩码，三个种子共享这 360 张测试图。已用逐图预测独立复算两组准确率、Macro F1 及配对计数。[评估方案](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/test_evaluation_20261126/protocol.json) · [配对测试结果](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/test_evaluation_20261126/results.json) · [逐图预测](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/test_evaluation_20261126/predictions.json)

### 当前划分的基线测试结果

| 模型 | seed 42 / 52 / 62 测试准确率 | 测试准确率均值 ± 样本标准差 | Macro F1 均值 | GFLOPs |
| --- | --- | --- | ---: | ---: |
| ResNet-50 | 96.39% / 96.67% / 95.83% | 96.30% ± 0.42 个百分点 | 0.9631 | 15.2513 |
| MobileNetV3-Large | 98.06% / 97.22% / 97.22% | 97.50% ± 0.48 个百分点 | 0.9750 | 0.8022 |
| DenseNet-121 | 98.33% / 98.61% / 98.33% | 98.43% ± 0.16 个百分点 | 0.9843 | 9.8733 |

九个最佳检查点在查看测试结果前已按验证准确率选定并记录 SHA-256。重载后复现了各自的验证指标，测试图像及标签顺序与父模型和剪枝模型的记录一致。剪枝模型在本次对照中平均测试准确率高于三种基线，MobileNetV3-Large 的计入 FLOPs 最低。各模型训练方案不同，且共享固定测试集。[评估方案](experiments/baselines_new_split_20261123/test_evaluation_20261126/protocol.json) · [完整结果及混淆矩阵](experiments/baselines_new_split_20261123/test_evaluation_20261126/results.json) · [基线逐样本预测](experiments/baselines_new_split_20261123/test_evaluation_20261126/predictions.json)

### 当前划分的基线验证结果

| 模型 | seed 42 / 52 / 62 的最佳验证准确率 | 均值 ± 样本标准差 | 参数量 | GFLOPs |
| --- | --- | --- | ---: | ---: |
| ResNet-50 | 98.33% / 96.67% / 98.33% | 97.78% ± 0.96 个百分点 | 23,520,326 | 15.2513 |
| MobileNetV3-Large | 98.61% / 97.78% / 98.33% | 98.24% ± 0.42 个百分点 | 4,209,718 | 0.8022 |
| DenseNet-121 | 98.89% / 98.33% / 98.61% | 98.61% ± 0.28 个百分点 | 6,960,006 | 9.8733 |

基线结果来自 SGD 0.001、随机初始化的 200 轮训练，使用首次达到最高验证准确率的权重。表中 FLOPs 为单张 299×299 输入的 Conv2d 与 Linear 运算，一次乘加计两次，排除 BN、激活、池化和偏置加法。见[基线队列与权重哈希](experiments/baselines_new_split_20261123/progress.json)。

### 搜索和重训练的验证结果

- 论文候选学习率 **0.01** 的 4 个体、1 代预试验中，未剪枝候选从 98.06% 降到三轮后 31.94%，膝点为 58.33% / 3.5491 GFLOPs。同预算、同 8 个候选槽位的 0.0001 试验中，膝点为 97.78% / 4.5971 GFLOPs，计算量取舍不同。进一步用三个种子比较四个固定初始结构，0.01 的三轮验证均值为 33.43%–46.76%，0.0001 为 90.56%–97.31%，排序也发生变化。[论文学习率预试验](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_pilot_seed42_20261121/summary.json) · [配对多种子结果](experiments/paper_mode_dp/split_exact_groups_20261121/fixed_candidates_multiseed_20261123/results.json)
- 固定父模型与两个候选后，用 42、52、62 三个种子复跑两档学习率，36 轮训练日志和 12 个最终验证结果均与原实验匹配。未剪枝模型从 98.06% 起步，0.01 下第一轮降至 **38.80%**，第三轮为 **33.43%**。只用打乱顺序的训练图重新估计第三轮 BatchNorm 统计后，0.01 下未剪枝和剪枝组分别回升至 **59.72%** 和 **58.06%**。按文件顺序校准时 68 个批次中有 64 个单类别批次，0.0001 两组在该条件下也大幅降分。[验证轨迹与损失](experiments/paper_mode_dp/split_exact_groups_20261121/candidate_lr_bn_diagnosis_20261126/results.json) · [校准批次顺序对照](experiments/paper_mode_dp/split_exact_groups_20261121/candidate_bn_calibration_order_20261126/results.json)
- 扩展复评到四个候选的全部 24 个检查点。BatchNorm 校准改变了两个学习率的三种子平均准确率排序。以平均验证误差与 FLOPs 计算，0.01 的前沿在校准前后均为 `i001、i002`，膝点均为 `i001`。0.0001 的前沿均为 `i000、i003、i002`，膝点均为未剪枝的 `i000`。逐种子筛选时，0.01 的 seed 42 膝点从 `i002` 变为 `i001`。这些 ID 省略公共前缀 `g000_`。[排名、前沿与膝点对照](experiments/paper_mode_dp/split_exact_groups_20261121/candidate_bn_pareto_20261126/results.json)
- seed 42 的 **8 个体、3 代、0.01** 搜索共 32 个槽位，28 个实际训练，4 个命中缓存。各代存活掩码数为 **8、7、8、6**，最终前沿有 5 条记录、4 种掩码。膝点 `g002_i003` 在第 2 代出现，重载验证为 **72.78%（262/360）**、**3.5560 GFLOPs**、742,164 参数。两段运行合计 **13 分 12 秒**，28 个权重文件占 **87.68 MiB**。逐代复算得到 238 个 1→0、0 个 0→1，未触发空组修复。[逐代审计](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_seed42_20261126/trajectory_audit.json) · [搜索结果](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_seed42_20261126/summary.json)
- 固定中等规模前沿的 4 种掩码，用 seed 52、62 各从父模型复跑 3 轮 SGD 0.01，共完成 8 组新训练。原膝点 `g002_i003` 三种子平均准确率最高（**55.28% ± 20.65 个百分点**）。按验证误差及 FLOPs 选取，合并三个种子与仅用新增种子均得到新膝点 `g003_i001`，其三种子均值为 **50.28% ± 1.94 个百分点**，计算量为 **3.4436 GFLOPs**。重载核验了全部 12 份权重。原膝点 seed 62 专门复跑，重现了 **32.50%（117/360）**、逐轮训练指标及全部模型张量。[前沿复评](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_front_rescore_20261126/results.json) · [检查与复跑记录](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_front_rescore_20261126/verification.json)
- **4 个体、2 代评分策略配对试验**使用同一父模型、初始掩码和候选训练协议。单种子搜索后复评共计 **14 次训练**，选出 `g002_i001`（43.43%，3.2916 GFLOPs）；搜索中三种子评分共计 **27 次训练**，选出 `g001_i002`（57.22%，3.4280 GFLOPs）。相同的 seed 72、82 追加复评后，两个膝点分别为 **53.19%** 和 **34.17%**。训练数含已核验的历史初始结果，两个膝点的追加复评另计 4 次。[配对结果](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_scoring_pair_20261126/comparison.json) · [追加种子复评](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_scoring_pair_20261126/independent_knees/results.json)
- 两代探索性搜索使用 0.0001，12 个槽位对应 10 种实际训练的掩码，每种用三个种子评分。膝点三轮验证 **92.69% ± 1.70 个百分点**。固定同一掩码重新从父模型继承权重，用 72、82、92 三个种子做三轮检查，结果为 **92.96% ± 0.70 个百分点**。[两代搜索](experiments/paper_mode_dp/split_exact_groups_20261121/group_mode_multiseed_2gen_low_20261123/summary.json) · [新种子验证](experiments/paper_mode_dp/split_exact_groups_20261121/group_knee_independent_20261123/results.json)
- 200 轮膝点重训练改用该膝点的代表性 seed 42 搜索权重初始化。seed 72、82、92 的最佳验证准确率分别为 99.44%、99.72%、99.72%，最佳轮次分别为 148、67、190。最佳验证均值为 **99.63% ± 0.16 个百分点**。[膝点重训练队列](experiments/paper_mode_dp/split_exact_groups_20261121/knee_retrain_multiseed_20261123/progress.json)

所有 ± 表示种子间样本标准差。最佳验证指标经过选轮，膝点还经过同一验证集的结构选择。旧划分上的结果仅用于历史追踪，其指标见[实验总览](EXPERIMENT_SUMMARY.md)。

## 5. 当前正在进行的任务

截至 2026-11-26，中等规模搜索、固定前沿的三种子复评及两种评分策略的配对搜索均已完成。30×40 剪枝搜索尚未启动。

## 6. 尚未解决的问题

- **完整规模复现待做。** 仓库记录的论文剪枝配置为 30 个个体、40 代、候选训练 3 轮、学习率 0.01。0.01 分支已实测到 8 个个体、3 代。此前三种子重训练和测试对应 4 个个体、2 代、0.0001 的探索性膝点。当前划分上的独立自动加深和架构搜索使用 seed 42。
- **论文实现细节仍有假设。** 论文完整初始拓扑和二值变异越界规则尚未明确。当前采用 `floor_clip`、空组修复、一个全保留个体和其余 0.9 初始保留概率。当前二值输入和变异范围在取整、裁剪后只产生 1→0，空组修复可产生 0→1。中等规模试验最终存活 6 种掩码，缓存避免了 4 次重复训练。
- **论文候选学习率不稳定。** BatchNorm 重估可部分恢复 0.01 下的验证准确率。重估后，0.01 下的全通道候选与固定剪枝候选 `g000_i002` 仍分别落后对应 0.0001 组 37.31 和 34.17 个百分点。固定前沿的复评改变了中等规模搜索的膝点。评分策略配对试验中，搜索评分种子和额外训练种子给出的两个膝点排序相反，仍需用额外搜索种子验证该现象。
- **剪枝取舍需要独立搜索验证。** 同预算对照已量化当前一个膝点的准确率与计算量取舍。进一步确认该取舍的稳定性需要独立训练父模型并重复结构搜索。三种标准基线采用随机初始化及 SGD 0.001，剪枝模型继承搜索权重并用 SGD 0.0001 重训练。
- **数据泛化范围有限。** 当前划分已排除跨子集完全相同的图像，但近似重复、同一钢卷或部件的来源分组仍未验证。当前测试集有 215 张图曾在旧训练集中，且该批图像已用于既有实验。新划分结论适用于这套固定划分，外部泛化仍待验证。
- **运行产物依赖本地保存。** Git 忽略数据、权重和日志，部分清单含本机绝对路径。迁移时需保留数据指纹、清单、最佳权重及完整恢复状态。加深和 MODE 的恢复粒度为候选，初始网络训练暂无轮级恢复。

## 7. 下一阶段的开发与实验计划

1. **用额外搜索种子重复评分策略对照。** 在每个搜索种子内保持两条策略的初始掩码配对，固定额外复评种子，比较选中膝点在追加种子下的验证结果和各策略的训练成本，再确定 30×40 的评分预算。按中等规模试验平均 28.00 秒和每个权重约 3.13 MiB、1,230 个全新单种子槽位线性估算，单种子完整搜索约需 9.57 小时和 3.76 GiB 权重空间。
2. **扩展独立性验证。** 增加从头训练的父模型与独立搜索种子。有可靠来源标注时按钢卷或部件分组，进一步审计近似重复，并优先使用额外数据验证泛化。

## 8. 关键代码文件及运行命令

| 入口或模块 | 用途 |
| --- | --- |
| [split_dataset_exact_groups.py](split_dataset_exact_groups.py)、[audit_split_duplicates.py](audit_split_duplicates.py) | 建立分组划分及清单，核查跨集合的文件和像素重复。旧 `split_dataset.py` 会清除后重建旧划分。 |
| [run_paper_mode_dp.py](run_paper_mode_dp.py)、[models/paper_mode_dp.py](models/paper_mode_dp.py)、[algorithms/paper_deepening.py](algorithms/paper_deepening.py) | 初始网络、残差块生成、加深候选训练与选取。 |
| [run_group_mode_pruning.py](run_group_mode_pruning.py)、[algorithms/mode_search.py](algorithms/mode_search.py)、[algorithms/group_genome.py](algorithms/group_genome.py)、[algorithms/residual_channel_pruning.py](algorithms/residual_channel_pruning.py) | 分组 MODE 搜索、淘汰与膝点、掩码编码、物理裁剪。`run_mode_pruning.py` 是早期仅剪中间通道的入口。 |
| [compare_fixed_candidates_multiseed.py](compare_fixed_candidates_multiseed.py)、[validate_group_knee_independent.py](validate_group_knee_independent.py) | 固定候选两学习率对比、膝点的新训练种子验证。 |
| [diagnose_candidate_learning_rate.py](diagnose_candidate_learning_rate.py)、[compare_candidate_bn_calibration_order.py](compare_candidate_bn_calibration_order.py) | 不扰动训练随机流的逐轮验证、原始与重估 BatchNorm 统计的配对比较。 |
| [compare_candidate_bn_pareto.py](compare_candidate_bn_pareto.py) | 复评固定候选，比较校准前后的平均及逐种子排序、Pareto 前沿和膝点。可从已记录的检查点恢复。 |
| [audit_group_mode_trajectory.py](audit_group_mode_trajectory.py) | 复算 floor/clip 搜索的逐代掩码和入选种群，核验缓存、恢复记录及权重哈希。 |
| [rescore_group_mode_front.py](rescore_group_mode_front.py) | 取已完成搜索前沿的唯一掩码，按新增种子补训，再汇总验证排名、Pareto 前沿与膝点。 |
| [prepare_group_mode_scoring_pair.py](prepare_group_mode_scoring_pair.py)、[compare_group_mode_scoring_pair.py](compare_group_mode_scoring_pair.py) | 核验并复用配对搜索的初始评分，比较策略成本和最终前沿，使用额外训练种子验证膝点。 |
| [retrain_group_knee.py](retrain_group_knee.py)、[run_retrain_multiseed.py](run_retrain_multiseed.py) | 膝点单种子训练与按参考清单追加种子。单项训练可按轮续跑。 |
| [run_unpruned_retrain_control.py](run_unpruned_retrain_control.py) | 用剪枝组已完成的队列作为配置参考，依次重训练同搜索的全通道候选。单项通过 `retrain_group_knee.py --unpruned-control` 运行。 |
| [evaluate_matched_retraining.py](evaluate_matched_retraining.py) | 核对两组训练配置及检查点，测试未剪枝权重，并与留存的剪枝组逐图预测配对。 |
| [evaluate_paper_deepening.py](evaluate_paper_deepening.py)、[evaluate_retrained_knee.py](evaluate_retrained_knee.py)、[compare_parent_pruned_test.py](compare_parent_pruned_test.py) | 父模型与剪枝权重评估，以及相同测试图像的配对计数。 |
| [run_baselines_new_split.py](run_baselines_new_split.py)、[train_baseline_new_split.py](train_baseline_new_split.py) | 当前划分的基线队列和单项训练。早期 `train_resnet50.py`、`train_mobilenetv3.py`、`train_densenet121.py` 默认读取旧划分。 |
| [evaluate_baselines_new_split.py](evaluate_baselines_new_split.py) | 重载基线队列的全部最佳权重，复现验证指标并汇总同划分测试结果、混淆矩阵与逐图预测。 |
| [utils/train_utils.py](utils/train_utils.py)、[utils/dataset_provenance.py](utils/dataset_provenance.py)、[profile_dynamic_model.py](profile_dynamic_model.py) | 一致的预处理和训练循环、数据来源校验、参数量与 FLOPs 口径。 |

以下为 PowerShell 示例，从项目根目录运行。运行环境核实为 Python 3.11.18、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、NumPy 2.4.6、RTX 5060 Ti。另依赖 Pillow、scikit-learn 和 matplotlib。示例复用已存在的父模型及搜索结果时，需先保留对应本地权重。新运行写入独立的 `experiments/repro` 子目录。

```powershell
$py = 'F:\Miniconda\envs\mode_dp\python.exe'
$data = 'datasets/NEU-CLS-split-exact-groups-20261121'
$paperRuns = 'experiments/paper_mode_dp/split_exact_groups_20261121'
$parent = "$paperRuns/formal_seed_42/checkpoints/final_deepened_parent.pth"
$search = "$paperRuns/group_mode_multiseed_2gen_low_20261123"
$retrain = "$paperRuns/knee_retrain_seed72_20261123"

# 当前运行状态和测试
Get-Content 'experiments/baselines_new_split_20261123/progress.json' -Raw
& $py -B -m unittest discover -s tests -q

# 复查数据划分
& $py -B audit_split_duplicates.py --dataset $data --output experiments/repro/split_audit.json

# 分别复跑自动加深、探索性搜索和膝点重训练
& $py -B -u run_paper_mode_dp.py --data-dir $data --output-dir experiments/repro/deepening_seed42 --phase all --seed 42
& $py -B -u run_group_mode_pruning.py --checkpoint $parent --data-dir $data --output-dir experiments/repro/mode_seed42 --seed 42 --evaluation-seeds 42 52 62 --population 4 --generations 2 --epochs 3 --lr 0.0001 --keep-probability 0.9 --f0 0.4 --cr 0.1 --binarization floor_clip --reuse-duplicate-genomes
& $py -B -u retrain_group_knee.py --parent $parent --data-dir $data --search-dir $search --output-dir experiments/repro/knee_seed72 --seed 72 --epochs 200 --lr 0.0001

# 复跑中等规模搜索并审计逐代结果
& $py -B -u run_group_mode_pruning.py --checkpoint $parent --data-dir $data --output-dir experiments/repro/mode_medium --seed 42 --population 8 --generations 3 --epochs 3 --lr 0.01 --keep-probability 0.9 --f0 0.4 --cr 0.1 --binarization floor_clip --reuse-duplicate-genomes
& $py -B audit_group_mode_trajectory.py --run-dir experiments/repro/mode_medium --output experiments/repro/mode_medium/trajectory_audit.json
& $py -B -u rescore_group_mode_front.py --search-dir experiments/repro/mode_medium --output-dir experiments/repro/mode_medium_front_rescore --seeds 52 62

# 复跑两种评分策略的配对试验
$scorePair = 'experiments/repro/mode_scoring_pair'
& $py -B prepare_group_mode_scoring_pair.py --pilot "$paperRuns/paper_lr_pilot_seed42_20261121" --fixed-scores "$paperRuns/fixed_candidates_multiseed_20261123/results.json" --output-dir $scorePair
$modeArgs = @('--checkpoint', $parent, '--data-dir', $data, '--seed', '42', '--population', '4', '--generations', '2', '--epochs', '3', '--lr', '0.01', '--keep-probability', '0.9', '--f0', '0.4', '--cr', '0.1', '--binarization', 'floor_clip', '--reuse-duplicate-genomes', '--resume')
$timing = [ordered]@{}
$timer = [System.Diagnostics.Stopwatch]::StartNew()
& $py -B -u run_group_mode_pruning.py @modeArgs --output-dir "$scorePair/single" --evaluation-seeds 42
if ($LASTEXITCODE -ne 0) { throw 'Single-seed search failed' }
$timing['single'] = $timer.Elapsed.TotalSeconds
$timer.Restart()
& $py -B -u run_group_mode_pruning.py @modeArgs --output-dir "$scorePair/multi" --evaluation-seeds 42 52 62
if ($LASTEXITCODE -ne 0) { throw 'Multi-seed search failed' }
$timing['multi'] = $timer.Elapsed.TotalSeconds
$timer.Restart()
& $py -B -u rescore_group_mode_front.py --search-dir "$scorePair/single" --output-dir "$scorePair/single_rescore" --seeds 52 62
if ($LASTEXITCODE -ne 0) { throw 'Single-seed front rescoring failed' }
$timing['single_rescore'] = $timer.Elapsed.TotalSeconds
$timing | ConvertTo-Json | Set-Content -LiteralPath "$scorePair/process_timing.json" -Encoding utf8
& $py -B -u compare_group_mode_scoring_pair.py --pair-dir $scorePair --check-seeds 72 82

# 复跑候选学习率诊断并比较校准批次顺序
& $py -B -u diagnose_candidate_learning_rate.py --reference "$paperRuns/fixed_candidates_multiseed_20261123/results.json" --output-dir experiments/repro/candidate_lr_bn
& $py -B -u compare_candidate_bn_calibration_order.py --trace experiments/repro/candidate_lr_bn/results.json --output-dir experiments/repro/candidate_bn_order
& $py -B -u compare_candidate_bn_pareto.py --reference "$paperRuns/fixed_candidates_multiseed_20261123/results.json" --output-dir experiments/repro/candidate_bn_pareto

# 重新评估已完成的剪枝权重，以及父模型与剪枝模型的逐图对照
& $py -B evaluate_retrained_knee.py --retrain-dir $retrain --data-dir $data --output-dir experiments/repro/knee_seed72_test
& $py -B compare_parent_pruned_test.py --output-dir experiments/repro/parent_pruned_test

# 对照同预算重训练的未剪枝和剪枝模型
& $py -B -u evaluate_matched_retraining.py --control-progress "$paperRuns/unpruned_retrain_control_20261126/progress.json" --pruned-test-dir "$paperRuns/paired_parent_pruned_20261123" --output-dir experiments/repro/matched_retraining_test

# 重新开始一套完整基线训练
& $py -B -u run_baselines_new_split.py --data-dir $data --output-dir experiments/repro/baselines --models resnet50 mobilenetv3 densenet121 --seeds 42 52 62 --epochs 200 --lr 0.001

# 统一评估已有的九个基线权重
& $py -B -u evaluate_baselines_new_split.py --queue experiments/baselines_new_split_20261123/progress.json --reference-dir "$paperRuns/paired_parent_pruned_20261123" --output-dir experiments/repro/baseline_test
```

从已有进度恢复时，使用原输出目录和参数并加 `--resume`。自动加深还需已经生成初始权重及加深状态文件。膝点和基线的 `latest.pth` 保存优化器和随机状态，最终评估使用 `best_final.pth`。
