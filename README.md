# 跨场强脑磁共振图像合成

**小组实验报告 · 83 页**　[在线阅读](docs/group-report.pdf) · [下载 PDF（含附录 A）](docs/group-report.pdf?raw=true)

**新版小组汇报 · 22 页**　[下载 PPTX（含逐页讲稿）](docs/group-22.pptx?raw=true) · [在线预览 PDF](docs/group-22.pdf)

[双路融合与层间平滑实验](extensions/fusion-smoothing/)见新版汇报第 14–15 页和[报告附录 A](docs/group-report.pdf#page=82)。两路预测的反向变化相互抵消，平均抵消量占两路平均幅度的 6.37%。在北邮 10 份实测 3 T 图像上做加噪对照后发现，降噪和混入邻层都能使 SSIM 升高、层间变化减弱。单看这两项指标无法判定是否过度平滑。

**历史汇报 · 16 页公开版**　[下载 PPTX（含逐页讲稿）](extensions/bupt-multisequence/slides/group-16.pptx?raw=true) · [下载 PDF](extensions/bupt-multisequence/slides/group-16.pdf?raw=true) · [在线预览](extensions/bupt-multisequence/slides/group-16.pdf)

16 页版的第 1–11 页沿用小组原稿，第 12–15 页用汇总统计图展示北邮实验，第 16 页共同总结 KCL 与北邮。

从低场脑 MRI 合成 3 T 影像，哪些输入能帮助恢复个体结构？三组课程实验依次比较单层重建、真实邻层与跨设备迁移，以及北邮多序列输入与双路融合。KCL 沿用同一份[受试者划分](splits/kcl_v1.json)（16 人训练、3 人验证、4 人测试）。北邮采用 10 人逐人留一，每折 9 人训练、1 人留出。

| 研究问题 | 阅读与汇报 | 复现与复核 |
|---|---|---|
| 原版实验 · 单层 U-Net 的四种损失对 T1、T2 有何影响？ | [原版报告](artifacts/epoch100/submission/KCL-MRI-report-100epochs.pdf) · [原版 PPT](artifacts/epoch100/submission/KCL-MRI-slides-100epochs.pptx) | [100 轮复现指南](RUN100.md) · [原版实验说明](docs/实验说明.md) |
| T1 扩展 · 真实邻层、生成路径和跨设备预训练能保留多少个体信息？ | [扩展报告](extensions/subject-fidelity/REPORT.md) · [12 页 PPT](extensions/subject-fidelity/slides/briefing.pptx) · [在线阅读 PDF](extensions/subject-fidelity/slides/briefing.pdf) | [实验目录](extensions/subject-fidelity/) · [原始数值与字段](extensions/subject-fidelity/raw/) · [输入清单](extensions/subject-fidelity/data/) · [完整复跑](extensions/subject-fidelity/REPRODUCE.md) |
| 北邮 0.2 T → 3 T · 已有三层 T1，再加 T2、FLAIR 或融合两个模型有多少收益？ | [实验结果](extensions/bupt-multisequence/README.md) · [汇报后五页 PPT](extensions/bupt-multisequence/slides/briefing.pptx) · [在线阅读 PDF](extensions/bupt-multisequence/slides/briefing.pdf) | [汇报总表](extensions/bupt-multisequence/tables/report_summary.csv) · [配对差值](extensions/bupt-multisequence/tables/contrasts.csv) · [复算与复现](extensions/bupt-multisequence/REPRODUCE.md) |

## 主要发现

| 数据与条件 | 平均 SSIM 的变化 | 如何解读 |
|---|---|---|
| [KCL 64 mT](extensions/subject-fidelity/tables/test.csv) · 重复中心层 → 真实邻层 | 0.5221 → **0.5574** | 4 人均提高。再融合到 0.5622 时，仅 2 人继续提高。 |
| [北邮 0.2 T](extensions/subject-fidelity/tables/transfer.csv) · 从头训练 → 预训练后单层微调 | 0.5163 → **0.5570** | 小组原实验有 9 人提高。沿用原表的 `adapt` 作为单层基线 M。 |
| [北邮多序列](extensions/bupt-multisequence/tables/contrasts.csv) · 三层 T1（B）→ 三序列各三层（D） | 0.5550 → **0.5583** | 6 人提高、4 人降低。均差 +0.0033，95% 配对重采样描述区间跨零。 |
| [北邮双路融合](extensions/bupt-multisequence/supplement.md) · D → D 与残差网络等权平均（H2） | 0.5583 → **0.5668** | 相对 D，10 人均提高，9 人强边缘误差降低。层间变化幅度比从 0.838 降至 0.806，仍需核对细节。 |

KCL 的真实邻层收益在北邮没有稳定复现。北邮 H2 比小组单层 M 的平均 SSIM 高约 0.0098。扩展模型另行预训练，M 与 H2 **仅比较均值**。上表的改善人数均来自同一实验内的逐人比较。

各数据集分别评价。北邮为公开配对数据，每人实测 15 层，留一折之间训练样本重叠。[Leiden 外部对照](extensions/subject-fidelity/tables/external_processed.csv)使用经过高场掩膜处理的衍生数据，完整掩膜下三层模型的 MAE 高于低场输入。本仓库未使用本组自采影像。

## 复核扩展结果与生成汇报

在仓库根目录运行。第一项只需 Python 3.9 或更新版本的标准库，第二项另需 NumPy。两项均无需下载影像或加载模型。

```bash
python3 extensions/subject-fidelity/verify.py
python3 extensions/bupt-multisequence/verify.py
```

如需从原稿和结果表[重新生成汇报](extensions/bupt-multisequence/REPRODUCE.md#生成小组汇报)，安装 `python-pptx` 后运行以下命令。

```bash
python3 extensions/bupt-multisequence/code/briefing.py
```

以下保留原版实验说明、权重位置和历史入口。后续实验分别位于 [subject-fidelity](extensions/subject-fidelity/) 和 [bupt-multisequence](extensions/bupt-multisequence/)，不改变原有运行目录。

---

# 超低场至高场脑磁共振图像合成

本实验基于 KCL 的 23 名健康成人配对影像，比较四种损失函数对 **64 mT 至 3 T** 脑 MRI 重建的影响。固定受试者划分和单通道 U-Net，四种 T1 方法分别训练 100 轮，另对 T2 影像微调 100 轮。

**[完整实验说明](docs/实验说明.md)** · [学术报告](artifacts/epoch100/submission/KCL-MRI-report-100epochs.pdf) · [汇报文稿](artifacts/epoch100/submission/KCL-MRI-slides-100epochs.pptx) · [训练与验证曲线](artifacts/epoch100/results/figures/loss100.png) · [复现指南](RUN100.md)

## 主要结果

在 4 名测试受试者上，结构约束模型均取得最高结构相似性，像素重建模型均取得最低平均绝对误差。对抗损失与感知约束产生更明显的颗粒状纹理，未带来更高的配对重建指标。表中轮次仅依验证集选定，测试指标按受试者等权平均。

| 序列与方法 | 选定轮次 | SSIM ↑ | PSNR ↑（dB） | MAE ↓ |
|---|---:|---:|---:|---:|
| T1 低场插值 | — | 0.3661 | 14.85 | 0.13829 |
| T1 像素重建 | 100 | 0.5108 | **19.21** | **0.07471** |
| T1 条件对抗 | 14 | 0.3810 | 17.60 | 0.09454 |
| T1 感知约束 | 14 | 0.3760 | 17.35 | 0.09613 |
| T1 结构约束 | 92 | **0.5260** | 19.07 | 0.07629 |
| T2 低场插值 | — | 0.2713 | 12.05 | 0.19570 |
| T2 迁移微调 | 90 | 0.3890 | 16.10 | 0.10319 |

![T1 的全部测试者、合成结果与统一色标的绝对误差](artifacts/epoch100/results/figures/T1_comparison.png)

每行对应一名测试受试者，展示有效轴位序列的中间层。数值来自该受试者全部有效层。左侧按结构相似性比较，右侧按平均绝对误差比较。绿色粗体为逐人最优值。

## 实验记录

| 内容 | 入口 |
|---|---|
| 队列与质控 | [固定划分](splits/kcl_v1.json) · [扫描清单](artifacts/manifests/scans.json) · [T1](artifacts/qc/T1/summary.csv) · [T2](artifacts/qc/T2/summary.csv) |
| 方法与实现 | [预处理](src/kcl_mri/data/prepare.py) · [网络](src/kcl_mri/models/__init__.py) · [损失](src/kcl_mri/training/losses.py) · [评估](src/kcl_mri/metrics.py) |
| 初始阶段 | [初始报告](artifacts/submission/KCL-MRI-report.pdf) · [初始汇报](artifacts/submission/KCL-MRI-slides.pptx) · [初始训练日志](artifacts/runs/) · [初始指标](artifacts/results/summary.csv) |
| 中期续训 | [阶段汇总](artifacts/continuation/summary.csv) · [续训日志](artifacts/continuation/run.log) |
| 100 轮训练 | [逐轮记录及配置](artifacts/epoch100/) · [续训日志](artifacts/epoch100/run.log) · [收敛统计](artifacts/epoch100/results/convergence.csv) |
| 选模和测试 | [冻结清单](artifacts/epoch100/results/freeze.json) · [逐人指标](artifacts/epoch100/results/subjects.csv) · [选定轮次与第 100 轮](artifacts/epoch100/results/summary.csv) |
| 复现资源 | [环境锁定](env/requirements-linux-cu126.txt) · [单元测试](tests/test_pipeline.py) · [匿名报告生成](report100/) · [汇报生成](slides100/) |

## 下载权重与独立推断

权重托管在[魔搭公开数据集](https://www.modelscope.cn/datasets/taiyigong3333/yixueyingxiang-benke/files)。目录 `KCL-MRI/` 包含 9 份生成器权重、[校验表](docs/models/SHA256SUMS)及[选择记录](docs/models/checkpoints.json)。五种方法对应十项评价，像素重建模型的两个轮次相同。主模型文件为 `weights/t1-structural-e092.pth`。

在仓库根目录运行以下命令，仅需标准库即可复算表格或下载并校验单份模型。传入 `--all` 可一次核验全部权重。

```bash
python scripts/check100.py
python scripts/download_weights.py
```

安装训练依赖后，令环境变量 `LOW_FILE` 指向一份低场轴位 T1 NIfTI 文件。输出为归一化二维切片及其空间映射。

```bash
PYTHONPATH=src python -m kcl_mri.infer --low "$LOW_FILE" \
  --checkpoint artifacts/downloads/weights/t1-structural-e092.pth --out prediction.npz
```

## 复现路径

- **核对已发布结果**。使用 `python scripts/inspect_results.py`、`python scripts/check_continuation.py` 和 `python scripts/check100.py` 分别检查初始、中期和最终结果。绘图命令见[复现指南](RUN100.md)。
- **重新训练**。按[扫描清单](artifacts/manifests/scans.json)准备数据，将 KCL 与本仓库放在同一级目录，保留配套 JSON。Linux 下运行 `bash scripts/reproduce100.sh`。检测到已发布记录时，脚本会为新训练创建独立目录。需要 NVIDIA GPU 和 uv。
- **实验边界**。同一组 4 名测试者在多个阶段接受评估。样本量有限，结果不支持 0.2 T、病变保真度或诊断性能的外推。仓库不含原始 NIfTI、完整三维预测、优化器状态或个人提交历史。

## 数据来源

[Váša 等，Imaging Neuroscience，2025](https://doi.org/10.1162/IMAG.a.930)。配对扫描取自 [OpenNeuro ds006557 v1.0.2](https://openneuro.org/datasets/ds006557/versions/1.0.2) 的同日子集。原数据集采用 [CC0](https://github.com/OpenNeuroDatasets/ds006557/blob/main/dataset_description.json)，划分和复核日志沿用公开数据集的研究编号。正文对测试受试者按固定顺序编号。
