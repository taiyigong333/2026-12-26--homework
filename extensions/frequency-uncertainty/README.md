# 频域功率谱（Radial PSD / HFEN）与零成本不确定性补充分析

本目录承接[双路融合与层间平滑分析](../fusion-smoothing/)提出的两个开放问题，在不重新训练模型的前提下，为跨场强脑 MRI 合成补充**频域保真度评估**与**逐像素不确定性预警**工具链：

1. **频域径向功率谱（2D FFT Radial PSD）与高频误差范数（HFEN）**：在空间频率维度区分“有效去噪”、“中高频过度平滑”与“高频伪影过冲”，弥补仅靠 SSIM/PSNR 无法判断细节保留的问题。
2. **零成本不确定性估计（Uncertainty Map）与误差校准**：利用已有模型分支分歧（如 KCL 的 `|A - D|` / 四模型标准差，或北邮的 `|D - R9|` / `H4` 镜像集成标准差，及可选的 `UNet` MC-Dropout），生成逐像素不确定性热图，并通过 Spearman 秩相关、Top-20% 高不确定区域误差富集比与稀疏化误差曲线（AUSE）检验其对真实重建误差的预警能力。

## 一、方法定义

### 1. 频域保真度（Radial PSD & HFEN）
- **掩膜去均值与加窗 2D FFT**：在前景掩膜内减去均值并将掩膜外置零，乘以二维 Hann 窗以抑制边缘频谱泄漏，随后计算二维功率谱并按整数径向频率半径求方位角平均，得到归一化空间频率 $f \in (0, 0.5]$ cycles/pixel 的径向功率谱 $P(f)$。
- **分频带能量比**：统计低频 $(0, 0.08]$、中频 $(0.08, 0.25]$ 与高频 $(0.25, 0.50]$ 三个频段相对 3 T 参考的能量比（$< 1$ 表示该频段偏平滑，$> 1$ 表示存在高频过冲或颗粒噪声），同时计算对数功率谱平均绝对差 `log_psd_l1`。
- **HFEN（高频误差范数）**：在前景掩膜内采用二维拉普拉斯高斯滤波（LoG，$\sigma = 1.5$），计算 $\|\mathrm{LoG}(\hat{y}) - \mathrm{LoG}(y)\|_2 / \|\mathrm{LoG}(y)\|_2$。

### 2. 零成本不确定性与误差校准
- **不确定性构建（无需重训）**：
  - **KCL 离线默认模式**：利用仓库已冻结的 `artifacts/epoch100/results/panels.npz`，计算两路最优确定性模型分歧 `|A - D|` 与四模型标准差 `std(A, B, C, D)`。
  - **北邮本地扩展模式**：直接读取[北邮推断脚本](../bupt-multisequence/code/infer.py)生成的本地折外 `.npy` 预测，计算双路分歧 `|D - R9|` 及 `H4` 四路集成标准差。
  - **MC-Dropout 可选模式**：加载任意 KCL `UNet` 权重，保持全部 `BatchNorm2d` 处于 `eval` 状态，仅对解码器 `Dropout(0.5)` 启用随机采样（默认 10 次前向）并计算逐像素标准差。
- **校准评价指标**（仅在前景掩膜内计算）：
  - **Spearman $\rho$ / Pearson $r$**：不确定性图与真实绝对误差 $|\hat{y} - y|$ 的像素级相关性；
  - **Top-20% 误差富集比**：不确定性最高 20% 像素的平均绝对误差与其余 80% 像素平均绝对误差之比；
  - **稀疏化误差曲线（AUSE）**：按不确定性从高到低逐步剔除像素，比较剩余像素归一化 MAE 曲线与理想 Oracle 曲线（按真实误差剔除）之间的面积差（越低说明不确定性排序越接近真实误差分布）。

## 二、快速运行与复核

从仓库根目录运行。默认 `kcl` 模式仅依赖 `numpy`、`scipy`、`matplotlib`，直接读取仓库内已有冻结切片 `artifacts/epoch100/results/panels.npz`，无需下载原始影像或 GPU：

```bash
# 1. 生成 KCL 频域功率谱与不确定性数值表及对比图
python extensions/frequency-uncertainty/analyze.py kcl

# 2. 复核生成表与 panels.npz 的确定性一致性（容差 < 1e-10）
python extensions/frequency-uncertainty/verify.py

# 3. 运行单元测试
python -m unittest tests/test_frequency_uncertainty.py -v
```

运行后将在本目录生成：
- `tables/kcl_psd_summary.csv`（4 名测试者各方法的 HFEN 与低/中/高频能量比）
- `tables/kcl_psd_curves.csv`（4 名测试者均值的径向功率谱曲线数据）
- `tables/kcl_uncertainty_calibration.csv`（逐人相关性、Top-20% 富集比与 AUSE）
- `figures/kcl_radial_psd.png`（径向功率谱与频带能量比对比图）
- `figures/kcl_uncertainty_maps.png`（4 名测试者不确定性热图与稀疏化曲线）

### 接入本地北邮 0.2 T 折外预测（供持有本地预测体积的组员使用）

```bash
python extensions/frequency-uncertainty/analyze.py bupt \
  --pred-dir /path/to/bupt_pred \
  --ref-dir /path/to/bupt_ref_npz
```

目录约定：`pred-dir/<sid>/` 含 `infer.py` 输出的 `input.npy`、`D.npy`、`R9.npy`、`H2.npy`、`H4.npy`（及可选 `D_mirrored.npy`、`R9_mirrored.npy`）；`ref-dir/<sid>.npz` 含 `y` 与 `mask`。

### 可选：使用 KCL 权重运行 MC-Dropout 推断

```bash
python extensions/frequency-uncertainty/analyze.py mc-dropout \
  --checkpoint artifacts/downloads/weights/t1-structural-e092.pth \
  --mc-samples 10 --seq T1
```

## 三、边界与局限

- KCL 默认离线模式基于 `artifacts/epoch100/results/panels.npz`（4 名测试受试者的中间有效轴位层），不含完整三维体积，因此结论仅反映中间有效层的面内频域与不确定性特征，不等同于全脑体积统计。
- 北邮 0.2 T 折外预测体积与模型权重未纳入公开仓库，需在持有本地预测目录的环境下运行 `bupt` 模式生成对应汇总表。
- 不确定性热图反映的是模型在当前训练分布下的认识分歧，不能直接替代临床诊断金标准或病灶保真度检验。
