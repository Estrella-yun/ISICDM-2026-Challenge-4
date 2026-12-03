"""Evaluate native and acquisition-perturbed images, or export V3 test predictions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
import torch

from cta_data import PLAIN_SUFFIX, SEED, axial_indices, compact_volume, load_volume, pair_cache, split_cases, write_json
from robust_cta import BACKBONE_V2, FORMAT, PRECISION, degraded_grid, load_pipeline, restore_axial
from train_cta import DEVICE, case_probability, classification_grid, load_checkpoint, load_classifier, load_generator, setup_cuda, synthesize_grid
from validate_cta import ImageMetrics, classification_metrics, load_pair, native_cta_path, reconstruct_native, save_nifti, write_csv


def case_scores(rows, label, prediction, threshold):
    return classification_metrics([row[label] for row in rows], [row[prediction] for row in rows], threshold, SEED)


def average_fields(rows, fields):
    return {field: float(np.mean([row[field] for row in rows])) for field in fields}


def training_summary(run):
    models = ("generator", "classifier_global", "classifier_local")
    result = {}
    for model in models:
        history = json.loads((run / f"{model}_history.json").read_text())
        selected = load_checkpoint(run / f"{model}_best.pt")
        result[model] = {"best_epoch": selected["epoch"], "completed_epochs": len(history),
                         "config": selected["config"], "seconds": sum(row["seconds"] for row in history),
                         "peak_gpu_gib": max(row["peak_gpu_gib"] for row in history)}
    return result


@torch.inference_mode()
def validate(args):
    pipeline = load_pipeline(args.run)
    old_model, old_precision, old_format = load_generator(args.baseline_v2)
    old_classifier = load_classifier(args.baseline_v2, "classifier_synthetic")
    with (args.baseline_v2 / "validation" / "case_metrics.csv").open(encoding="utf-8") as stream:
        original_v2 = {row["case_id"]: row for row in csv.DictReader(stream)}
    _, _, cases = split_cases(args.run)
    if {case.key for case in cases} != original_v2.keys() or any(int(original_v2[c.key]["label"]) != c.label for c in cases):
        raise ValueError("The baseline validation records do not match these cases")
    output = args.run / "validation"
    output.mkdir(exist_ok=True)
    rows = []
    comparisons = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (case, (native_ct, header, reference)) in enumerate(zip(cases, pool.map(load_pair, cases)), 1):
            compact_pair = np.load(pair_cache(args.run, case), mmap_mode="r")
            working_ct = compact_pair[0]
            synthetic = synthesize_grid(pipeline.generator, working_ct, PRECISION, FORMAT, args.batch)
            probability = pipeline.probability(working_ct, synthetic, header)
            image_scores = ImageMetrics()
            for slab, original, prediction in reconstruct_native(native_ct, working_ct, synthetic, header, args.native_batch):
                target = torch.tensor(np.ascontiguousarray(reference[slab]), dtype=torch.float32, device=DEVICE)
                image_scores.add(prediction, original, target)
            rows.append({"case_id": case.key, "label": case.label, "probability": probability,
                         "predicted_label": int(probability >= pipeline.rule["threshold"]), **image_scores.result()})

            coarser_ct, positions = degraded_grid(working_ct, case.key)
            restored_ct = restore_axial(torch.as_tensor(coarser_ct, device=DEVICE), positions, len(working_ct)).round().short().cpu().numpy()
            old_coarse = synthesize_grid(old_model, coarser_ct, old_precision, old_format, args.batch)
            new_coarse = synthesize_grid(pipeline.generator, coarser_ct, PRECISION, FORMAT, args.batch)
            old_cta = restore_axial(old_coarse, positions, len(working_ct))
            new_cta = restore_axial(new_coarse, positions, len(working_ct))
            old_grid = classification_grid(restored_ct, old_cta, old_classifier.recipe)
            old_clean = float(original_v2[case.key]["synthetic_cta_probability"])
            old_degraded = case_probability(old_classifier, old_grid)
            new_degraded = pipeline.probability(restored_ct, new_cta, header)
            target = torch.tensor(np.asarray(compact_pair[1]), dtype=torch.float32, device=DEVICE)
            comparisons.append({
                "case_id": case.key, "label": case.label, "v2_clean_probability": old_clean,
                "v2_degraded_probability": old_degraded, "v3_clean_probability": probability,
                "v3_degraded_probability": new_degraded,
                "v2_degraded_grid_mae_hu": (old_cta - target).abs().mean().item(),
                "v3_degraded_grid_mae_hu": (new_cta - target).abs().mean().item(),
                "v2_absolute_probability_shift": abs(old_degraded - old_clean),
                "v3_absolute_probability_shift": abs(new_degraded - probability),
            })
            if i % 5 == 0 or i == len(cases):
                print(f"Evaluated {i}/{len(cases)} cases in both acquisition conditions", flush=True)

    clean = {"cases": len(cases), "training": training_summary(args.run),
             "generation": average_fields(rows, image_scores.result()),
             "classification": case_scores(rows, "label", "probability", pipeline.rule["threshold"]),
             "probability_rule": pipeline.rule}
    stress = {"cases": len(comparisons), "condition": "2x axial sampling interval with low-pass filtering, 10 HU noise and case-level HU offset"}
    for name, threshold in (("v2", old_classifier.threshold), ("v3", pipeline.rule["threshold"])):
        stress[name] = {
            "clean": case_scores(comparisons, "label", f"{name}_clean_probability", threshold),
            "degraded": case_scores(comparisons, "label", f"{name}_degraded_probability", threshold),
            "mean_probability_shift": float(np.mean([row[f"{name}_absolute_probability_shift"] for row in comparisons])),
            "degraded_grid_mae_hu": float(np.mean([row[f"{name}_degraded_grid_mae_hu"] for row in comparisons])),
        }
    write_csv(output / "case_metrics.csv", rows)
    write_json(output / "metrics.json", clean)
    write_csv(output / "robustness_cases.csv", comparisons)
    write_json(output / "robustness.json", stress)
    print(f"Native and acquisition-perturbed validation results saved to {output}", flush=True)


@torch.inference_mode()
def predict(args, pipeline=None, organizer_dir=None):
    if pipeline is None:
        pipeline = load_pipeline(args.run)
    inputs = sorted(args.plain_dir.glob("*" + PLAIN_SUFFIX))
    if not inputs:
        raise ValueError(f"No test inputs found using the plain-CT filename suffix: {args.plain_dir}")
    output = organizer_dir if organizer_dir is not None else args.run / "submission"
    threshold = float(pipeline.rule["threshold"]) if organizer_dir is not None else None
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError("The frozen operating threshold must be in [0, 1]")
    images = output / "synthetic_cta"
    images.mkdir(parents=True, exist_ok=True)
    result = []
    with ThreadPoolExecutor(max_workers=6) as reader, ThreadPoolExecutor(max_workers=4) as writer:
        pending = []
        for i, (path, (native_ct, header)) in enumerate(zip(inputs, reader.map(load_volume, inputs)), 1):
            key = path.name.removesuffix(PLAIN_SUFFIX)
            working_ct = compact_volume(native_ct, axial_indices(header, len(native_ct)))
            synthetic = synthesize_grid(pipeline.generator, working_ct, PRECISION, FORMAT, args.batch)
            probability = pipeline.probability(working_ct, synthetic, header)
            native = np.empty(native_ct.shape, dtype=np.int16)
            for slab, _, changed in reconstruct_native(native_ct, working_ct, synthetic, header, args.native_batch):
                native[slab] = changed.short().cpu().numpy()
            pending.append(writer.submit(save_nifti, native_cta_path(images, key), native, header))
            row = {"case_id": key}
            if threshold is not None:
                row["predicted_label"] = int(probability >= threshold)
            row["probability"] = probability
            result.append(row)
            if i % 10 == 0 or i == len(inputs):
                print(f"Exported predictions for {i}/{len(inputs)} plain CT cases", flush=True)
        for write in pending:
            write.result()
    write_csv(output / "predictions.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "predict"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline-v2", type=Path, default=BACKBONE_V2)
    parser.add_argument("--plain-dir", type=Path, default=Path("/root/bs/data/test/plain"))
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--native-batch", type=int, default=24)
    args = parser.parse_args()
    if min(args.batch, args.native_batch) < 1:
        parser.error("Batch sizes must be positive")
    setup_cuda(SEED)
    if args.stage == "validate":
        validate(args)
    else:
        predict(args)
