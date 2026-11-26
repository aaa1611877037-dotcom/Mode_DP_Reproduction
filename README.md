# MODE-DP 论文复现实验

本项目在 NEU-CLS 钢材表面缺陷分类数据集上复现 MODE-DP 的自动加深和多目标结构化剪枝流程。项目结构、复跑命令与后续计划见 [PROJECT_STATUS.md](PROJECT_STATUS.md)，实验演进和配置差异见 [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md)。

## 当前进度

- 已完成 ResNet-50、MobileNetV3-Large 和 DenseNet-121 的三种子基线训练及同划分测试。自动加深父模型在当前验证集上达到 98.06%。
- 在 `0.0001` 探索分支，同预算重训练后的剪枝模型平均测试准确率为 98.98%，未剪枝组为 99.54%，剪枝使 FLOPs 减少 18.26%。[配对测试结果](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/test_evaluation_20261126/results.json)
- 在论文候选学习率 `0.01` 下，已完成 8 个体、3 代搜索及前沿复评。随后用 4 个体、2 代比较单种子搜索后复评与搜索中多种子评分，两个膝点在额外训练种子上的排名发生反转。下一步是更换搜索种子验证该现象，再确定 30 个体、40 代的评分预算。[配对试验](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_scoring_pair_20261126/comparison.json)

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [models/](models/) 与 [algorithms/](algorithms/) | 残差网络、自动加深、通道依赖、剪枝与 MODE 搜索 |
| [train/](train/) 与 [utils/](utils/) | 训练、验证、数据指纹和检查点工具 |
| [experiments/](experiments/) | 实验配置、验证记录、测试结果和可复现性审计 |
| [tests/](tests/) | 剪枝、评分、数据来源和训练恢复的单元测试 |

## 数据与模型文件

Git 仓库收录源码、实验配置、JSON 指标和必要图表。恢复模型或继续训练时，在本地准备对应数据划分、模型权重和完整进度状态。部分实验 JSON 记录了原机器路径，迁移时按实际位置调整运行参数和引用路径。

项目原划分存在一组跨训练集和测试集的完全重复图像。新的 `NEU-CLS-split-exact-groups-20261121` 按完全相同的图像分组，并保留 6:2:2 的类别比例；近似重复及同一钢卷/部件来源尚未得到验证。新测试集包含旧训练集中出现过的图像，因此不要用旧权重在新测试集上声称独立评估。

`split_dataset_exact_groups.py` 根据本地 `datasets/NEU-CLS-organized` 创建新划分，记录每张图的来源和哈希。原 `split_dataset.py` 会删除并重建原划分目录，运行前应检查路径并确保已有数据已备份。

## 环境和使用

代码使用 Python、PyTorch、torchvision、NumPy、Pillow、scikit-learn 和 matplotlib。实验使用支持 CUDA 的 PyTorch 环境；应按设备安装匹配的 PyTorch 与 torchvision。测试运行方式：

```powershell
python -m unittest discover -s tests -v
```

论文实验主流程的入口为 `run_paper_mode_dp.py`、`run_group_mode_pruning.py` 和 `retrain_group_knee.py`。这些入口支持显式数据目录；新的实验会保存数据指纹，防止误用不同划分的检查点。自动加深和 MODE 搜索支持 `--resume`，恢复点位于已完成的候选之间；初始网络训练中断后不支持按轮次恢复。
