# MODE-DP 论文复现实验

本项目在 NEU-CLS 钢材表面缺陷分类数据集上，探索论文 MODE-DP 的自动加深和多目标结构化剪枝方法。实验记录、配置差异和结果限制见 [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md)。

## 当前进度

- 完成 ResNet-50、MobileNetV3 和 DenseNet-121 基线实验，以及自动加深、物理通道剪枝和小规模 MODE 搜索。
- 新划分上的 seed 42 自动加深模型达到 98.06% 验证准确率；这不是测试集结果。
- 已验证论文候选训练学习率与较低学习率在两个固定结构上的差异；论文规模的 30 个个体、40 代搜索尚未完成。
- 论文未完整披露初始网络结构和二进制越界处理，当前实现包含记录在实验总览中的假设。

## 数据与模型文件

数据集、`.pth` 权重、日志和临时文件不包含在 Git 仓库中。模型恢复和继续训练需要单独备份原始数据、对应划分、权重和进度记录。部分实验 JSON 包含原机器路径，迁移到其他机器时需要重新配置路径；仅有 JSON 不足以恢复检查点。

项目原划分存在一组跨训练集和测试集的完全重复图像。新的 `NEU-CLS-split-exact-groups-20261121` 按完全相同的图像分组，并保留 6:2:2 的类别比例；近似重复及同一钢卷/部件来源尚未得到验证。新测试集包含旧训练集中出现过的图像，因此不要用旧权重在新测试集上声称独立评估。

`split_dataset_exact_groups.py` 根据本地 `datasets/NEU-CLS-organized` 创建新划分，记录每张图的来源和哈希。原 `split_dataset.py` 会删除并重建原划分目录，运行前应检查路径并确保已有数据已备份。

## 环境和使用

代码使用 Python、PyTorch、torchvision、NumPy、Pillow、scikit-learn 和 matplotlib。实验使用支持 CUDA 的 PyTorch 环境；应按设备安装匹配的 PyTorch 与 torchvision。测试运行方式：

```powershell
python -m unittest discover -s tests -v
```

论文实验主流程的入口为 `run_paper_mode_dp.py`、`run_group_mode_pruning.py` 和 `retrain_group_knee.py`。这些入口支持显式数据目录；新的实验会保存数据指纹，防止误用不同划分的检查点。自动加深和 MODE 搜索支持 `--resume`，恢复点位于已完成的候选之间；初始网络训练中断后不支持按轮次恢复。

下一步实验应在新划分上使用从头训练的父模型，继续对照论文学习率分支，调查候选训练稳定性，再考虑完整规模搜索。
