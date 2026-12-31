# KCL T2 合成：T1 初始化与随机初始化对照

本实验补充小组报告第 27、76 页缺少的 T2 随机初始化对照。沿用 splits/kcl_v1.json 的 16/3/4 人划分。T1 预热 10 轮后进行 20 轮像素重建，本次选中 A 第 18 轮初始化迁移组。对照组从随机参数开始。两组均用 U-Net、像素 L1、学习率 0.00005、批量 4、种子 42，各训练 T2 100 轮（13700 步）。预算只计 T2 阶段，迁移组另有 30 轮 T1 成本。

## 结果

两组均固定第 100 轮，在相同四名测试者内配对后按人等权汇总。

|方法|SSIM ↑|MAE ↓|PSNR (dB) ↑|
|---|---:|---:|---:|
|T1 初始化|0.38747|0.10468|15.983|
|随机初始化|0.37953|0.10423|15.927|
|迁移减随机|+0.00794|+0.00045|+0.056|

迁移组第 20 轮验证 SSIM（0.3788）接近随机组第 60 轮（0.3777）。测试 SSIM 有 3/4 人改善，最大增益为 0.02861，去掉该人后其余三人平均差仅 +0.00105。MAE 有两人改善。单种子、小样本下，早期收敛优势比末轮收益更明确。固定学习率限制了对其他优化策略的推断。

paired_test.json 保存逐人分数和配对差。两个 history.csv 的验证指标每两轮记录一次，config.json 和 complete.json 分别记录运行配置与验证选模摘要。主比较采用 final.pth，摘要中的 best 仅供参考。

## 从仓库根目录复现（PowerShell）

本次使用 CUDA 版 PyTorch 2.5.1+cu121，需可用 NVIDIA GPU。准备 KCL 配对数据，将下方路径改为包含 sub-* 的目录。使用独立输出目录，先检查 qc 下的配准图再训练。

```powershell
$env:PYTHONPATH = 'src'
$kcl = 'data/two_datas/KCL'
foreach ($seq in 'T1','T2') {
    python -m kcl_mri.data.prepare --seq $seq --root $kcl --out artifacts/t2_pair --jobs 2
}
python scripts/t2_pair.py check
python scripts/t2_pair.py train
python scripts/t2_pair.py evaluate
```

可设置环境变量 T2_PAIR_RUNS 指向独立权重目录，训练与评价需保持一致。评价输出 artifacts/t2_pair/paired_test.json，已有同名文件时会拒绝覆盖。不同环境的配准和训练可能产生数值差异。
