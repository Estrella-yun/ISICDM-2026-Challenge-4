"""Verify and package predictions, or score them against local test references."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
from zipfile import ZIP_STORED, ZipFile

from isal import igzip
import nibabel as nib
import numpy as np
from openpyxl import load_workbook
import torch

from cta_data import ENHANCE_SUFFIX, HU_MAX, HU_MIN, PLAIN_SUFFIX, SEED, load_volume, split_cases, write_json
from train_cta import DEVICE, load_checkpoint, setup_cuda
from validate_cta import ImageMetrics, classification_metrics, write_csv


def submission_inputs(run, test_dir, organizer_dir=None, threshold=None):
    folder = organizer_dir if organizer_dir is not None else run / "submission"
    plain = {p.name.removesuffix(PLAIN_SUFFIX): p for p in (test_dir / "plain").glob("*" + PLAIN_SUFFIX)}
    if not plain:
        raise ValueError("No test CT volumes matched the dataset filename convention")
    if any(re.fullmatch(r"[A-Za-z0-9_-]+", key) is None for key in plain):
        raise ValueError("The test set contains unexpected characters in a case ID")
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        expected_fields = ["case_id", "predicted_label", "probability"] if organizer_dir is not None else [
            "case_id", "probability"]
        if reader.fieldnames != expected_fields:
            raise ValueError(f"Expected prediction columns: {', '.join(expected_fields)}")
        rows = list(reader)
    probabilities = {row["case_id"]: float(row["probability"]) for row in rows}
    if len(probabilities) != len(rows) or probabilities.keys() != plain.keys():
        raise ValueError("Prediction IDs do not match the test CT IDs exactly")
    if not all(0.0 <= probability <= 1.0 for probability in probabilities.values()):
        raise ValueError("Classification probabilities must be finite and within [0, 1]")
    if organizer_dir is not None:
        if threshold is None or not 0.0 <= threshold <= 1.0:
            raise ValueError("Organizer predictions require a frozen classification threshold in [0, 1]")
        if any(row["predicted_label"] != str(int(probabilities[row["case_id"]] >= threshold)) for row in rows):
            raise ValueError("A predicted class differs from the frozen rule or is outside {0, 1}")
    images = folder / "synthetic_cta"
    generated = {path.name.removesuffix(ENHANCE_SUFFIX): path for path in images.iterdir()
                 if path.is_file() and path.name.endswith(ENHANCE_SUFFIX)}
    if generated.keys() != plain.keys() or len(list(images.iterdir())) != len(generated):
        raise ValueError("Submission CTA files do not match the test CT IDs exactly")
    return folder, plain, generated, probabilities


def read_header(path):
    with igzip.open(path, "rb") as stream:
        return nib.Nifti1Header.from_fileobj(stream)


def same_grid(a, b):
    return a.get_data_shape() == b.get_data_shape() and np.allclose(
        a.get_best_affine(), b.get_best_affine(), atol=1e-4, rtol=0,
    )


def package(run, test_dir, archive_name="cta_submission_v2.zip", organizer_dir=None, probability_rule=None):
    threshold = read_threshold(probability_rule) if organizer_dir is not None else None
    folder, plain, generated, _ = submission_inputs(run, test_dir, organizer_dir, threshold)
    for key in sorted(plain):
        source = read_header(plain[key])
        result = read_header(generated[key])
        if not same_grid(source, result) or result.get_data_dtype() != np.int16 or result.get_slope_inter() != (1.0, 0.0):
            raise ValueError(f"Incorrect output NIfTI grid or storage type: {key}")
    if organizer_dir is None:
        paths = [folder / "predictions.csv", *sorted(generated.values())]
        files = [(path, path.relative_to(folder).as_posix()) for path in paths]
        archive = run / archive_name
    else:
        files = [(path, path.name) for path in sorted(generated.values())]
        archive = folder / archive_name
    temp = archive.with_suffix(".zip.tmp")
    with ZipFile(temp, "w", compression=ZIP_STORED, allowZip64=True) as bundle:
        for path, name in files:
            bundle.write(path, name)
    with ZipFile(temp, "r") as bundle:
        expected = {name: path.stat().st_size for path, name in files}
        entries = bundle.infolist()
        contents = {entry.filename: entry.file_size for entry in entries}
        if len(entries) != len(expected) or contents != expected or bundle.testzip() is not None:
            raise ValueError("Submission ZIP verification failed")
    temp.replace(archive)
    print(f"Verified and packaged {len(plain)} native-grid CTA files in {archive}", flush=True)
    if organizer_dir is not None:
        print(f"Verified {len(plain)} labeled prediction records in {folder / 'predictions.csv'}", flush=True)


def read_threshold(path):
    return float(json.loads(path.read_text())["threshold"])


def test_labels(path, keys, develop_groups):
    workbook = load_workbook(path, read_only=True, data_only=True)
    labels = {}
    try:
        values = iter(workbook["病例标签"].values)
        fields = next(values)
        for row in values:
            record = dict(zip(fields, row))
            key = record["病例ID"]
            if key not in keys:
                continue
            if key in labels or record["数据集"] not in {"测试集", "多中心测试集"} or record["二分类标签"] not in (0, 1):
                raise ValueError(f"Unexpected test label row for {key}")
            if record["患者分组ID"] in develop_groups:
                raise ValueError(f"Test patient group also appears in development: {key}")
            labels[key] = int(record["二分类标签"])
    finally:
        workbook.close()
    if labels.keys() != keys:
        raise ValueError("Local workbook does not provide one test label for every prediction")
    return labels


def scoring_images(paths):
    plain, output, reference = paths
    if not reference.is_file():
        return "missing_reference", None
    source, source_header = load_volume(plain)
    prediction, generated_header = load_volume(output)
    if not same_grid(source_header, generated_header):
        raise ValueError(f"Generated geometry differs from the test CT: {output.name}")
    with igzip.open(reference, "rb") as stream:
        header = nib.Nifti1Header.from_fileobj(stream)
    if not same_grid(source_header, header):
        return "reference_grid_mismatch", None
    return "scored", (source, prediction, load_volume(reference)[0])


@torch.inference_mode()
def score(run, test_dir, workbook, batch, probability_rule=None):
    _, plain, generated, probabilities = submission_inputs(run, test_dir)
    keys = sorted(plain)
    develop_groups = {case.patient_group for split in split_cases(run) for case in split}
    labels = test_labels(workbook, plain.keys(), develop_groups)
    if probability_rule is None:
        threshold = load_checkpoint(run / "classifier_synthetic_best.pt")["threshold"]
    else:
        threshold = read_threshold(probability_rule)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The frozen operating threshold must be in [0, 1]")
    setup_cuda(SEED)
    rows = []
    numerical = []
    paths = [(plain[key], generated[key], test_dir / "enhance" / (key + ENHANCE_SUFFIX)) for key in keys]
    empty_metrics = {f"{prefix}_{metric}": "" for prefix in ("synthetic", "plain")
                     for metric in ("mae_hu", "psnr_db", "ssim", "soft_tissue_mae_hu")}
    with ThreadPoolExecutor(max_workers=6) as reader:
        for i, (key, (status, volumes)) in enumerate(zip(keys, reader.map(scoring_images, paths)), 1):
            metrics = empty_metrics
            if volumes is not None:
                image_score = ImageMetrics()
                for start in range(0, len(volumes[0]), batch):
                    slab = slice(start, start + batch)
                    original, result, target = (torch.tensor(np.ascontiguousarray(volume[slab]),
                                                dtype=torch.float32, device=DEVICE) for volume in volumes)
                    image_score.add(result, original, target)
                metrics = image_score.result()
                numerical.append(metrics)
            rows.append({"case_id": key, "label": labels[key], "probability": probabilities[key],
                         "predicted_label": int(probabilities[key] >= threshold), "image_pair_status": status, **metrics})
            if i % 20 == 0 or i == len(keys):
                print(f"Compared {i}/{len(keys)} frozen test predictions with local references", flush=True)
    combined = {
        "local_test_cases": len(keys),
        "positives": sum(labels.values()),
        "negatives": len(keys) - sum(labels.values()),
        "local_image_pairs_scored": len(numerical),
        "image_pairs_without_reference": sum(row["image_pair_status"] == "missing_reference" for row in rows),
        "image_reference_grid_mismatches": sum(row["image_pair_status"] == "reference_grid_mismatch" for row in rows),
        "generation": {metric: float(np.mean([row[metric] for row in numerical])) for metric in empty_metrics} if numerical else {},
        "generation_metric_settings": {"hu_window": [HU_MIN, HU_MAX], "psnr_range_hu": HU_MAX - HU_MIN,
                                       "ssim": "axial Gaussian 11x11, sigma 1.5, population covariance",
                                       "aggregation": "unweighted mean of per-case native-grid metrics"},
        "classification": classification_metrics([labels[key] for key in keys], [probabilities[key] for key in keys], threshold, SEED),
    }
    destination = run / "test_evaluation"
    destination.mkdir(exist_ok=True)
    write_csv(destination / "case_metrics.csv", rows)
    write_json(destination / "metrics.json", combined)
    print(f"Test metrics saved for {len(keys)} cases to {destination / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("package", "score"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, default=Path("/root/bs/data/test"))
    parser.add_argument("--workbook", type=Path, default=Path("/root/bs/data/train/主动脉配准数据400例_标签.xlsx"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--archive-name", default="cta_submission_v2.zip")
    parser.add_argument("--probability-rule", type=Path)
    parser.add_argument("--organizer-dir", type=Path, help="Package only CTA files and verify the separate classification CSV")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("The batch size must be positive")
    if args.organizer_dir is not None and (args.stage != "package" or args.probability_rule is None):
        parser.error("--organizer-dir requires package mode and --probability-rule")
    if args.stage == "package":
        if Path(args.archive_name).name != args.archive_name or not args.archive_name.endswith(".zip"):
            parser.error("Archive name must be a ZIP filename in the run directory")
        package(args.run, args.test_dir, args.archive_name, args.organizer_dir, args.probability_rule)
    else:
        score(args.run, args.test_dir, args.workbook, args.batch, args.probability_rule)
