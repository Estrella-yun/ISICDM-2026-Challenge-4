"""Assemble V5 results with the existing E07 V2 through V4 controls."""
import csv
import json

import numpy as np

from aorta_v5_prior import PRIOR_VERSION, V5, cohort
from roi_e07_evaluate import COMMIT, FULL_KEYS, MODELS, ROI_KEYS, RUN as E07_RUN


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def format_score(value, decimals):
    return f"{value:.{decimals}f}" if value is not None else "N/A"


def log_items(pattern, stage=None):
    for file in (V5 / "logs").glob(pattern):
        for line in file.read_text().splitlines():
            if line.startswith('{'):
                record = json.loads(line)
                if stage is None or record.get("stage") == stage:
                    yield record


def empty_priors(split):
    keys = []
    for key, _ in cohort(split):
        with np.load(V5 / "ncct_prior" / split / f"{key}.npz", allow_pickle=False) as data:
            if not data["mask"].any():
                keys.append(key)
    return keys


def write_report():
    freeze = read(V5 / "frozen_selection.json")
    delivered = read(V5 / "completed.json")
    history = read(V5 / "training_history.json")
    records = history["history"]
    lines = ["# V5 主动脉局部三维精修", "",
             "本地采用实验 07 的统一主动脉代理 ROI。主办方的真腔、假腔掩膜和具体 HU 预处理参数尚未公布，正式评分以主办方计算为准。", "",
             "## 生成结果", "",
             "| 实验组 | 具体生成方法 | 评价数据 | ROI MAE ↓ (HU) | ROI PSNR ↑ (dB) | ROI SSIM ↑ | 全图 MAE ↓ (HU) | 全图 PSNR ↑ (dB) | 全图 SSIM ↑ |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    details, extras = [], []
    method = "NCCT 主动脉先验约束的三维精修，V4 底图与 V2 辅助输入"
    for split, label in (("val", "Val40"), ("test", "旧 Test200")):
        v5 = read(V5 / "evaluation" / split / "summary.json")
        prior = read(E07_RUN / "evaluation" / split / "formal/summary.json")
        scores = {"v5": v5["models"]["candidate"]["metrics"], **{name: m["metrics"] for name, m in prior["models"].items()}}
        fields = (*ROI_KEYS, *(f"full_{key}" for key in FULL_KEYS))
        for name, values in scores.items():
            row = [name.upper(), method if name == "v5" else MODELS[name][0], label]
            row += [format_score(values.get(key), precision) for key, precision in zip(fields, (3, 3, 4, 3, 3, 4))]
            lines.append("| " + " | ".join(row) + " |")
        for reference in ("v4", "v2"):
            da, dp, ds = (scores["v5"][key] - scores[reference][key] for key in ROI_KEYS)
            details.append(f"- {label} 上 V5 相对 {reference.upper()} 的差值为 ROI MAE {da:+.3f} HU、PSNR {dp:+.3f} dB、SSIM {ds:+.4f}。")
        with (V5 / "evaluation" / split / "case_metrics.csv").open(newline="") as stream:
            cases_v5 = {row["case_id"]: row for row in csv.DictReader(stream)}
        with (E07_RUN / "evaluation" / split / "formal/case_metrics.csv").open(newline="") as stream:
            cases_v4 = {row["case_id"]: row for row in csv.DictReader(stream) if row["model"] == "v4"}
        mae, _, ssim = ROI_KEYS
        mae_wins = sum(float(row[mae]) < float(cases_v4[key][mae]) for key, row in cases_v5.items())
        ssim_wins = sum(float(row[ssim]) > float(cases_v4[key][ssim]) for key, row in cases_v5.items())
        details.append(f"- {label} 相对 V4，V5 在 {mae_wins}/{len(cases_v5)} 例降低 ROI MAE，在 {ssim_wins}/{len(cases_v5)} 例提高 ROI SSIM。")
        if split == "test":
            da, dp, ds = (scores["v5"][key] - value for key, value in zip(ROI_KEYS, (117.817, 29.693, 0.7308)))
            details.append(f"- 旧 Test200 上 V5 相对师兄主动脉先验三维精修参考均值的差值为 ROI MAE {da:+.3f} HU、PSNR {dp:+.3f} dB、SSIM {ds:+.4f}。双方参考掩膜尚未逐例核对。")
        phases = v5.get("phases", {"evaluation": v5})
        minutes = sum(phase["compute_and_io_seconds"] for phase in phases.values()) / 60
        peak = max(phase["peak_rss_gib"] for phase in phases.values())
        extras.append(f"- {label} 评分与 I/O 累计 {minutes:.2f} 分钟，评分进程 RSS 峰值 {peak:.2f} GiB。 [逐例分数](evaluation/{split}/case_metrics.csv) · [逐例 QC](evaluation/{split}/case_qc.csv) · [汇总](evaluation/{split}/summary.json)")
    lines += ["", f"Val40 冻结选择为 **{freeze['selected'].upper()}**。V5 晋级要求 ROI MAE 低于 V4 且 ROI SSIM 至少持平，旧 Test200 在冻结后复评。V4 的全图指标复用上一轮同协议结果。", "",
              *details, "", "## 模型和训练", "",
              "使用官方训练目录的 160 例开发病例。对平扫 CT 生成约 2 mm 的 TotalSegmentator 主动脉先验，针对先验及邻近体素采三维图块。V4 提供底图，V2 提供辅助增强估计。三维残差以先验外沿约 12 mm 的平滑权重衰减。训练损失由近主动脉 HU 绝对误差、7×7×7 局部三维 SSIM 损失和轴向梯度差组成。真实 CTA 强度用于训练监督，Val40 和旧 Test200 的真实 CTA 及其掩膜仅进入评分。", "",
              "逐轮监控将残差恢复到原始 NCCT 网格并按整数 HU 舍入，再投影到 E07 评价 ROI。一个带非零人工残差的 Val40 病例与完整原空间重建的 E07 ROI MAE 相差约 0.0000001 HU。最终候选使用实际保存的原空间 NIfTI 执行正式 E07 三项指标。", "",
              f"GPU 批大小 64，BF16，最多 24 轮，早停耐心 6 轮。实际训练 {len(records)} 轮，最优第 {history['best_epoch']} 轮。各轮合计 {sum(row['seconds'] for row in records)/60:.2f} 分钟，训练 GPU 峰值 {max(row['gpu_peak_gib'] for row in records):.2f} GiB，训练进程 RSS 峰值 {max(row['peak_rss_gib'] for row in records):.2f} GiB。 [训练日志](logs/train.log) · [逐轮指标](training_history.json) · [冻结决策](frozen_selection.json)", "",
              "## 掩膜、评价协议与运行记录", "",
              "复用上一轮的 240 份真实 CTA 派生参考掩膜，Val40 40/40、旧 Test200 200/200 通过原空间和覆盖 QC。V5 新建的平扫先验仅用于定位和精修，与参考掩膜分别保存。", "",
              f"先验配置为 `{PRIOR_VERSION}`，`total`、`aorta`、`fast` 3 mm。先验位于 `ncct_prior`，原参考掩膜位于 `../e07_roi/reference_masks`。", ""]
    for split, label in (("train", "Train160"), ("val", "Val40"), ("test", "旧 Test200")):
        empty = empty_priors(split)
        seconds = [item["seconds"] for item in log_items("prior*.log") if item.get("split") == split and not item.get("reused")]
        timing = f"，定位单例耗时中位数 {np.median(seconds):.1f} 秒" if seconds else ""
        lines.append(f"- {label} 平扫先验 {len(cohort(split)) - len(empty)}/{len(cohort(split))} 非空{timing}" +
                     (f"，空掩膜病例为 {', '.join(empty)}。验证或测试空掩膜病例沿用 V4 并计入队列。" if empty else "。"))
    lines += ["", f"正式评价复用 E07 `{COMMIT}`。预测恢复到原 NCCT 尺寸、坐标及 HU 后，转 canonical RAS，在 NCCT 派生的约 2 mm 网格上线性重采样图像、最近邻重采样掩膜。HU 截断 `[-1000, 3000]`，PSNR 范围 4000 HU。SSIM 在 ROI 内有效窗口中心计算，保留周围真实强度。按 E07 实际代码计算截断 HU 的 SSIM，逐病例等权平均。 [本地协议](../e07_roi/evaluation_protocol.json)", "",
              *extras, "", "## 交付文件", "",
              f"- [NIfTI 图像 ZIP]({delivered['nifti_zip']}) · [分类 CSV]({delivered['classification_csv']})",
              "- 分类结果沿用冻结的 V4 分类器。ZIP 与 CSV 对应服务器现有旧 Test200 队列。", ""]
    target = V5 / "report.md"
    temporary = target.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(target)
    print(target, flush=True)


if __name__ == "__main__":
    write_report()
