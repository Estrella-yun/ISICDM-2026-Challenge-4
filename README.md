# ISICDM 2026 Challenge 4 · V5 主动脉局部三维精修

V5 使用平扫 CT 派生的主动脉先验定位精修范围，以冻结的 V4 sCTA 为底图、V2 sCTA 为辅助输入。三维残差网络联合优化主动脉邻域的 HU 绝对误差、局部三维 SSIM 和轴向梯度误差，并将残差映射回原始 NCCT 空间。

## 源码入口

| 文件 | 用途 |
|---|---|
| `code/aorta_v5.py` | 三维残差网络、裁块准备、训练和推理 |
| `code/aorta_v5_prior.py` | 从平扫 CT 构建主动脉先验 |
| `code/aorta_v5_pipeline.py` | 训练、Val40 选优、旧 Test200 复评和打包 |
| `code/roi_e07_evaluate.py` | 原空间 sCTA 的 E07 ROI 和全图评价 |
| `code/aorta_v5_report.py` | 汇总候选与历史对照结果 |

[V5 训练协议](runs/cta_aorta_v5/protocol.json) · [本地评价协议](runs/e07_roi/evaluation_protocol.json)

## 本地复现条件

- 使用 Python 3.12、CUDA 版 PyTorch、NumPy、SciPy、scikit-learn、NiBabel、isal 和 openpyxl。主动脉先验使用 TotalSegmentator 2.11.0，实验环境采用单独的分割虚拟环境。
- 本地准备配对 NCCT/CTA 数据、冻结的 V2/V4 生成器权重及其数据清单。Val40 和旧 Test200 复评还需要对应的基础 sCTA、真实 CTA 派生参考掩膜及前序 E07 评价缓存。脚本沿用实验服务器的 `/root/bs` 目录约定，迁移时按本地目录配置路径。
- 将 `build_aorta_reference_roi.py`、`evaluate_g4_test200.py`、`metrics_chunked.py` 和 `cohort.py` 从固定 E07 提交按本地使用安排放在 `references/e07/code/`。`cohort.py` 需要本地的 `references/e07/recovery/private_cohort_exclusions.json`。对应本项目原始 Val40/旧 Test200 队列时，内容为 `{"excluded_case_ids": []}`。 [E07 源码和固定提交](https://github.com/tangaii/ISCDM-2026/tree/6fbfb0be4e749d7cdd09362030f7e244c160e5f5/experiments/experiment07_safe_recovery_innovation)

三个生成权重和独立 NCCT 推理用法见 [V5 迁移说明](V5_TRANSFER_README.md)。病例数据、掩膜、患者级结果、运行缓存和提交压缩包均在本地管理。

## 本地生成指标

以下结果采用 E07 主动脉代理 ROI 及全图补充评价。正式成绩以主办方的评价协议为准。

| 队列 | ROI MAE (HU) | ROI PSNR (dB) | ROI SSIM | 全图 MAE (HU) | 全图 PSNR (dB) | 全图 SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Val40 | 125.474 | 29.604 | 0.7148 | 64.662 | 27.710 | 0.8216 |
| 旧 Test200 | 107.742 | 30.837 | 0.7673 | 63.588 | 27.865 | 0.8320 |
