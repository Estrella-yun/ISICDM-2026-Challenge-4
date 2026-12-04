# V5 主动脉增强 CT 生成迁移

输入为 3D NCCT NIfTI（`.nii` 或 `.nii.gz`），输出为同尺寸、同 affine 的整数 HU sCTA（`*_enhance.nii.gz`）。独立入口通过真实 NCCT 构建先验，适合把 sCTA 交给已有的 FlexiCT DeltaFusion 分类器。

## 权重和冻结关系

| 路径 | 字节数 | SHA256 |
|---|---:|---|
| `runs/cta_improved_v2/generator_best.pt` | 1,064,701 | `35e6a60597f5e318cfd6c5b3595a07ef96890b7161953c65be7573218ff273ce` |
| `runs/cta_structure_v4/generator_blend.pt` | 3,192,741 | `a85aa1e0f5ca1dadf276b1e604eace9f036e339a724f6e3a0cf431d5fddd5233` |
| `runs/cta_aorta_v5/refiner_best.pt` | 96,405 | `fa624f411eb47c52983eb9eaf50b50132289e39331c18c82e9c0247dd7712263` |

- V2 是独立的 2.5D 辅助生成器，Best epoch 为 7。V3 的生成分支是 `0.25 × V1 + 0.75 × V3 微调`。V4 的生成分支是 `0.75 × V3 融合 + 0.25 × V4 微调`。嵌套的三套参数随 V4 原始 checkpoint 一起提供。V2 在 V5 阶段提供辅助输入。
- V5 使用 V4 底图，加载 Best epoch **13** 的三维精修器，残差倍率 **1.0**。V2 和 V5 是去掉训练状态的原参数导出，张量、数据类型和推理配置均保持一致。V4 与正式原文件字节一致。
- `load_generator_weight()` 分别从 `train_cta.py` 和 `structure_cta.py` 加载 V2、V4。V5 用 `load_checkpoint()` 读取 `model` 和 `gain`，用 `Refiner.load_state_dict()` 恢复原结构。权重通过 `torch.load(..., weights_only=True)` 读取。

[V3 冻结配置](runs/cta_robust_v3/generator_selection.json) · [V4 冻结配置](runs/cta_structure_v4/generator_selection.json) · [V5 训练协议](runs/cta_aorta_v5/protocol.json) · [V5 冻结记录](runs/cta_aorta_v5/frozen_selection.json)

## 环境

- 生成环境使用 Python 3.12、PyTorch 2.9.0（CUDA 12.9，BF16）、NumPy 1.26.0、SciPy 1.11.3、NiBabel 5.3.2、scikit-learn 1.3.2、isal 1.9.1、openpyxl 3.1.5。使用适配迁移机器和 CUDA 驱动的 PyTorch 构建。
- 先验环境使用 TotalSegmentator 2.11.0、nnunetv2 2.6.2、PyTorch 2.9.0、NiBabel 5.3.2、NumPy 2.5.5、SciPy 1.18.1、SimpleITK 2.5.8、acvl-utils 0.2.8。用 `--totalseg-python /path/to/seg-env/bin/python` 指定单独环境，省略时使用启动推理的 Python。
- TotalSegmentator 使用 `task=total`、`roi_subset=["aorta"]`、`fast=True`、`no_derived_masks=True`。上游 Task297（3 mm 主分割）和 Task298（6 mm 定位）由 TotalSegmentator 下载缓存。离线机器可预放解压后的两套上游权重，用 `TOTALSEG_WEIGHTS_PATH` 指定其父目录。首次使用共享缓存时，先让单个进程下载完两套权重，再开启双卡并行。 [Task297](https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip) · [Task298](https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset298_TotalSegmentator_total_6mm_1559subj.zip)

## 运行

在仓库根目录执行，输入目录只放待处理的 NCCT。

```bash
python code/infer_v5_ncct_only.py \
  --input-dir /path/to/ncct \
  --output-dir /path/to/scta \
  --v2-weight runs/cta_improved_v2/generator_best.pt \
  --v4-weight runs/cta_structure_v4/generator_blend.pt \
  --v5-weight runs/cta_aorta_v5/refiner_best.pt \
  --device cuda:0
```

双卡使用同一个输入目录，在两条命令分别追加 `--shards 2 --shard 0 --device cuda:0` 和 `--shards 2 --shard 1 --device cuda:1`。可按需要指定先验 Python。独立推理只读取新 NCCT、三个生成权重以及上述上游分割权重。

## 预处理和原空间输出

1. V2／V4 采用历史生成器的 LAS 切片布局，在轴向按约 1.5 mm 选取切片，平面压到 256×256。紧凑图像截断至 `[-1024,1200]` HU、舍入，除以 500 后以 5 张相邻切片送入生成器。使用正式 BF16 推理，先在紧凑网格得到增强残差，再按轴向插值和平面双线性插值重建原空间 V2／V4。
2. 先验使用 canonical RAS 的 NCCT 派生约 2 mm 网格，保持各轴端点体素中心。用 TotalSegmentator 提取主动脉，裁剪掩膜包围盒加 16 个体素。先验通道在掩膜内为 1，向外按距离在 6 个体素内线性衰减，约为 12 mm。少于 32 个掩膜体素时输出 V4 底图。
3. V5 四通道为 `clip(NCCT,-1000,1500)/400`、`clip(V4,-1000,1500)/400`、`clip(V2-V4,-600,600)/400`、主动脉软权重。精修器按 BF16 推理，修正量为 `360 × tanh(网络输出) × 软权重 × gain`，以线性插值映射至原 NCCT 物理空间，叠加到 V4 并舍入成 int16 HU，NIfTI 缩放为 1、截距为 0。

历史正式本地结果可以查看 [Val40 汇总](runs/cta_aorta_v5/evaluation/val/summary.json) 和 [旧 Test200 汇总](runs/cta_aorta_v5/evaluation/test/summary.json)。它们采用 E07 主动脉代理 ROI 和补充全图评价。
