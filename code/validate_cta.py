"""Evaluate held-out pairs or synthesize CTA and predict from plain CT alone."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

from isal import igzip
import nibabel as nib
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from cta_data import (
    ENHANCE_SUFFIX, HU_MAX, HU_MIN, LAS, PLAIN_SUFFIX, SEED, axial_indices, compact_volume,
    load_volume, pair_cache, source_signature, split_cases, write_json,
)
from train_cta import (
    DEVICE, case_probability, classification_grid, load_checkpoint, load_classifier,
    load_generator, setup_cuda, synthesize_grid,
)


def write_csv(path, records):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def native_cta_path(directory, key):
    return directory / (key + ENHANCE_SUFFIX)


def native_hu_image(volume, header):
    affine = header.get_best_affine()
    orientation = nib.orientations.ornt_transform(LAS, nib.orientations.io_orientation(affine))
    native = nib.orientations.apply_orientation(volume.transpose(2, 1, 0), orientation)
    image = nib.Nifti1Image(native, affine, header=header)
    image.set_data_dtype(np.int16)
    image.header.set_slope_inter(1.0, 0.0)
    return image


def save_nifti(path, volume, header):
    write_native_nifti(path, native_hu_image(volume, header))


def write_native_nifti(path, image):
    temp = path.with_suffix(".gz.tmp")
    with igzip.open(temp, "wb", compresslevel=1) as stream:
        image.to_file_map({"image": nib.FileHolder(fileobj=stream)})
    temp.replace(path)


def reconstruct_native(plain, compact, synthetic, header, batch):
    device = synthetic.device
    indices = axial_indices(header, len(plain))
    if len(indices) != len(synthetic):
        raise ValueError("Cached image depth differs from the source NIfTI")
    correction = synthetic - torch.tensor(np.asarray(compact), device=device, dtype=torch.float32)
    for start in range(0, len(plain), batch):
        end = min(start + batch, len(plain))
        position = np.arange(start, end)
        right = np.searchsorted(indices, position, side="right").clip(1, len(indices) - 1)
        left = right - 1
        weight = (position - indices[left]) / (indices[right] - indices[left])
        weight = torch.tensor(weight, device=device, dtype=torch.float32)[:, None, None]
        first = correction[torch.as_tensor(left, device=device)]
        second = correction[torch.as_tensor(right, device=device)]
        residual = first.lerp(second, weight)
        residual = F.interpolate(residual[:, None], size=plain.shape[1:], mode="bilinear", align_corners=False)[:, 0]
        original = torch.tensor(np.ascontiguousarray(plain[start:end]), device=device, dtype=torch.float32)
        output = (original + residual).round().clamp_(-32768, 32767)
        yield slice(start, end), original, output


class ImageMetrics:
    """Accumulate full native-volume MAE/PSNR and axial Gaussian SSIM."""

    def __init__(self):
        weight = torch.arange(-5, 6, device=DEVICE, dtype=torch.float32).div(1.5).square().mul(-0.5).exp()
        weight /= weight.sum()
        self.horizontal = weight.reshape(1, 1, 1, 11)
        self.vertical = weight.reshape(1, 1, 11, 1)
        self.totals = np.zeros((2, 4), dtype=np.float64)
        self.voxels = 0
        self.soft_voxels = 0
        self.ssim_locations = 0

    def add(self, synthetic, plain, target):
        soft = (plain > -200) & (plain < 300)
        target = target.clamp(HU_MIN, HU_MAX)
        synthetic = synthetic.clamp(HU_MIN, HU_MAX)
        plain = plain.clamp(HU_MIN, HU_MAX)
        errors = torch.stack((synthetic - target, plain - target))
        absolute = errors.abs()
        spatial = (1, 2, 3)
        mae = absolute.sum(dim=spatial)
        mse = errors.square().sum(dim=spatial)
        soft_mae = (absolute * soft[None]).sum(dim=spatial)

        dynamic = HU_MAX - HU_MIN
        a, b, c = [(x - HU_MIN) / dynamic for x in (target, synthetic, plain)]
        depth, height, width = a.shape
        planes = torch.stack((a, b, c, a.square(), b.square(), c.square(), a * b, a * c), dim=1)
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            filtered = F.conv2d(F.conv2d(planes.reshape(-1, 1, height, width), self.horizontal), self.vertical)
        stats = filtered.reshape(depth, 8, height - 10, width - 10).unbind(dim=1)
        mean_a, mean_b, mean_c, square_a, square_b, square_c, cross_ab, cross_ac = stats
        var_a = (square_a - mean_a.square()).clamp_min(0)
        ssim = []
        for mean, square, cross in ((mean_b, square_b, cross_ab), (mean_c, square_c, cross_ac)):
            var = (square - mean.square()).clamp_min(0)
            covariance = cross - mean_a * mean
            similarity = ((2 * mean_a * mean + 0.01**2) * (2 * covariance + 0.03**2)) / (
                (mean_a.square() + mean.square() + 0.01**2) * (var_a + var + 0.03**2)
            )
            ssim.append(similarity.sum())
        self.totals += torch.stack((mae, mse, soft_mae, torch.stack(ssim)), dim=1).cpu().numpy()
        self.voxels += target.numel()
        self.soft_voxels += soft.sum().item()
        self.ssim_locations += depth * (height - 10) * (width - 10)

    def result(self):
        result = {}
        for prefix, (ae, se, soft_ae, ssim_sum) in zip(("synthetic", "plain"), self.totals):
            mse = se / self.voxels
            result.update({
                f"{prefix}_mae_hu": float(ae / self.voxels),
                f"{prefix}_psnr_db": float(10 * np.log10((HU_MAX - HU_MIN)**2 / max(mse, 1e-12))),
                f"{prefix}_ssim": float(ssim_sum / self.ssim_locations),
                f"{prefix}_soft_tissue_mae_hu": float(soft_ae / max(self.soft_voxels, 1)),
            })
        return result


def classification_metrics(labels, probabilities, threshold, seed):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    positive, negative = probabilities[labels == 1], probabilities[labels == 0]
    pairwise = (positive[:, None] > negative).astype(float) + 0.5 * (positive[:, None] == negative)
    rng = np.random.default_rng(seed)
    pos_bags = rng.integers(len(positive), size=(2000, len(positive)))
    neg_bags = rng.integers(len(negative), size=(2000, len(negative)))
    aucs = pairwise[pos_bags[:, :, None], neg_bags[:, None, :]].mean(axis=(1, 2))
    tp = int((positive >= threshold).sum())
    tn = int((negative < threshold).sum())
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auroc_95ci": np.quantile(aucs, [0.025, 0.975]).tolist(),
        "brier_score": float(np.square(probabilities - labels).mean()),
        "sensitivity": tp / len(positive), "specificity": tn / len(negative),
        "threshold_from_tuning": threshold,
        "true_positive": tp, "false_negative": len(positive) - tp,
        "true_negative": tn, "false_positive": len(negative) - tn,
    }


def load_pair(case):
    original, header = load_volume(case.plain)
    target, _ = load_volume(case.enhance)
    return original, header, target


@torch.inference_mode()
def evaluate(args):
    fit, tune, cases = split_cases(args.run)
    source = json.loads((args.run / "data_manifest.json").read_text())["source_signature"]
    if any(source_signature(case) != source[case.key] for case in cases):
        raise ValueError("A validation NIfTI changed after the preparation stage")
    generator, precision, fmt = load_generator(args.run)
    synthetic_classifier = load_classifier(args.run, "classifier_synthetic")
    plain_classifier = load_classifier(args.run, "classifier_plain")
    output = args.run / "validation"
    images = output / "synthetic_cta"
    images.mkdir(parents=True, exist_ok=True)
    records = []
    torch.cuda.reset_peak_memory_stats(DEVICE)

    with ThreadPoolExecutor(max_workers=4) as reader, ThreadPoolExecutor(max_workers=3) as writer:
        writes = []
        for i, (case, (original, header, target)) in enumerate(zip(cases, reader.map(load_pair, cases)), 1):
            compact = np.load(pair_cache(args.run, case), mmap_mode="r")[0]
            generated = synthesize_grid(generator, compact, precision, fmt, args.batch)
            volume = classification_grid(compact, generated, synthetic_classifier.recipe)
            scores = ImageMetrics()
            native_output = np.empty(original.shape, dtype=np.int16)
            for slab, plain, prediction in reconstruct_native(original, compact, generated, header, args.native_batch):
                expected = torch.tensor(np.ascontiguousarray(target[slab]), device=DEVICE, dtype=torch.float32)
                scores.add(prediction, plain, expected)
                native_output[slab] = prediction.short().cpu().numpy()
            writes.append(writer.submit(save_nifti, native_cta_path(images, case.key), native_output, header))
            combined_probability = case_probability(synthetic_classifier, volume)
            plain_probability = case_probability(plain_classifier, volume)
            records.append({
                "case_id": case.key, "label": case.label,
                "synthetic_cta_probability": combined_probability,
                "plain_ct_probability": plain_probability,
                "predicted_label": int(combined_probability >= synthetic_classifier.threshold),
                **scores.result(),
            })
            if i % 5 == 0 or i == len(cases):
                print(f"Validated {i}/{len(cases)} original-resolution volumes", flush=True)
        for write in writes:
            write.result()

    actual = [row["label"] for row in records]
    names = ("generator", "classifier_synthetic", "classifier_plain")
    checkpoints = {name: load_checkpoint(args.run / (name + "_best.pt")) for name in names}
    histories = {name: json.loads((args.run / f"{name}_history.json").read_text()) for name in names}
    result = {
        "cases": {"fit": len(fit), "tune": len(tune), "validation": len(cases),
                  "validation_positive": sum(actual), "validation_negative": len(actual) - sum(actual)},
        "selected_epochs": {name: state["epoch"] for name, state in checkpoints.items()},
        "completed_epochs": {name: len(history) for name, history in histories.items()},
        "training_config": {name: state["config"] for name, state in checkpoints.items()},
        "training_seconds": {name: sum(row["seconds"] for row in history) for name, history in histories.items()},
        "training_peak_gpu_gib": {name: max(row["peak_gpu_gib"] for row in history) for name, history in histories.items()},
        "generation": {key: float(np.mean([row[key] for row in records])) for key in scores.result()},
        "generation_metric_settings": {"hu_window": [HU_MIN, HU_MAX], "psnr_range_hu": HU_MAX - HU_MIN,
                                        "ssim": "axial Gaussian 11x11, sigma 1.5, population covariance",
                                        "aggregation": "unweighted mean of per-case native-grid metrics",
                                        "soft_tissue_definition": "-200 < plain HU < 300"},
        "classification": {
            "plain_and_synthetic": classification_metrics(actual, [row["synthetic_cta_probability"] for row in records],
                                                          synthetic_classifier.threshold, SEED),
            "plain_only": classification_metrics(actual, [row["plain_ct_probability"] for row in records],
                                                 plain_classifier.threshold, SEED),
        },
        "evaluation_peak_gpu_gib": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,
    }
    write_csv(output / "case_metrics.csv", records)
    write_json(output / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


@torch.inference_mode()
def predict(args):
    generator, precision, fmt = load_generator(args.run)
    classifier = load_classifier(args.run, "classifier_synthetic")
    inputs = sorted(args.plain_dir.glob("*.nii.gz"))
    if not inputs:
        raise ValueError(f"No compressed NIfTI files found in {args.plain_dir}")
    if args.output.resolve() == args.plain_dir.resolve():
        raise ValueError("Keep inference outputs in a separate directory from source CT")
    args.output.mkdir(parents=True, exist_ok=True)
    images = args.output / "synthetic_cta"
    images.mkdir(exist_ok=True)
    keys = [path.name.removesuffix(".nii.gz").removesuffix(PLAIN_SUFFIX.removesuffix(".nii.gz")) for path in inputs]
    if len(set(keys)) != len(inputs):
        raise ValueError("Plain inputs contain duplicate case IDs")
    records = []
    with ThreadPoolExecutor(max_workers=6) as reader, ThreadPoolExecutor(max_workers=4) as writer:
        writes = []
        for i, (key, (original, header)) in enumerate(zip(keys, reader.map(load_volume, inputs)), 1):
            compact = compact_volume(original, axial_indices(header, len(original)))
            generated = synthesize_grid(generator, compact, precision, fmt, args.batch)
            volume = classification_grid(compact, generated, classifier.recipe)
            native = np.empty(original.shape, dtype=np.int16)
            for slab, _, prediction in reconstruct_native(original, compact, generated, header, args.native_batch):
                native[slab] = prediction.short().cpu().numpy()
            writes.append(writer.submit(save_nifti, native_cta_path(images, key), native, header))
            records.append({"case_id": key, "probability": case_probability(classifier, volume)})
            if i % 10 == 0 or i == len(keys):
                print(f"Synthesized and classified {i}/{len(keys)} cases from plain CT", flush=True)
        for write in writes:
            write.result()
    write_csv(args.output / "predictions.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--native-batch", type=int, default=16)
    parser.add_argument("--plain-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.native_batch) < 1 or bool(args.plain_dir) != bool(args.output):
        parser.error("Batch sizes must be positive. Plain-CT inference requires --plain-dir and --output together.")
    setup_cuda(SEED)
    if args.plain_dir:
        predict(args)
    else:
        evaluate(args)
