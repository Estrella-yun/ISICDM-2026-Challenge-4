"""Evaluate native sCTA with E07's pinned Test200 spatial and metric functions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import resource
import time

import nibabel as nib
import numpy as np
from isal import igzip

from roi_e07_reference import CTA_SUFFIX, E07, PROJECT, RUN, cases, reference_module

MODELS = {
    "v4": ("V4 结构损失微调与 V3 融合", "cta_structure_v4", "organizer_submission"),
    "v3": ("V3 采集增强微调与 V1 融合", "cta_robust_v3", "submission"),
    "v2": ("V2 2.5D 残差生成器", "cta_improved_v2", "submission"),
}
ROI_KEYS = ("roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d")
FULL_KEYS = ("mae_hu", "psnr_db", "ssim_local_3d")
COMMIT = (E07 / "COMMIT").read_text().strip()
EVAL = reference_module("evaluate_g4_test200")
METRICS = reference_module("metrics_chunked")


def native_data(path):
    # Keep NIfTI scaling and orientation in nibabel; change only gzip decoding.
    with igzip.open(path, "rb") as stream:
        image = nib.Nifti1Image.from_file_map({"image": nib.FileHolder(fileobj=stream)}, mmap=False)
        data = np.asanyarray(image.dataobj)
    return nib.Nifti1Image(data, image.affine, image.header)


def canonical(path):
    return nib.as_closest_canonical(native_data(path))


def grid_for_ncct(path):
    image = nib.load(str(path), mmap=True)
    # E07 uses the NCCT lattice and header only. Orient a zero-stride array
    # with the same shape to avoid inflating the unused NCCT voxel data.
    geometry = nib.Nifti1Image(np.broadcast_to(np.uint8(0), image.shape), image.affine, image.header)
    return EVAL.evaluation_grid(geometry)


def all_predictions(split):
    paths = {}
    for name, (_, run_name, submission) in MODELS.items():
        run = PROJECT / "runs" / run_name
        if split == "test":
            directory = run / submission / "synthetic_cta"
        elif name == "v2":
            directory = run / "validation/synthetic_cta"
        else:
            directory = RUN / "predictions" / name / "val"
        paths[name] = directory
    return paths


def same_space(a, b):
    return a.ndim == b.ndim == 3 and a.shape == b.shape and np.allclose(a.affine, b.affine, atol=1e-5, rtol=0)


def stat_token(*paths):
    return [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in paths]


def reference_context(split, key, ncct_path, target_path, mask_path):
    cache = RUN / "roi_context" / split / f"{key}.npz"
    signature = json.dumps([COMMIT, stat_token(ncct_path, target_path, mask_path)])
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as record:
            if record["signature"].item() == signature:
                return tuple(record[name] for name in ("target", "roi", "local_affine", "shape", "affine", "spacing"))
    _, shape, affine, spacing = grid_for_ncct(ncct_path)
    mask = canonical(mask_path)
    target = canonical(target_path)
    if not same_space(mask, target):
        raise ValueError(f"E07 reference mask grid differs from paired CTA: {split}/{key}")
    roi_grid = EVAL.load_resampled(mask, shape, affine, order=0) > 0.5
    slices = EVAL.roi_bbox(roi_grid, halo=3)
    local_affine = affine.copy()
    local_affine[:3, 3] = (affine @ np.asarray([*(part.start for part in slices), 1.0]))[:3]
    roi = roi_grid[slices].copy()
    target_roi = EVAL.load_resampled(target, roi.shape, local_affine, order=1)
    if not np.isfinite(target_roi).all():
        raise ValueError(f"Non-finite reference intensities: {split}/{key}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_name(f".{cache.name}.tmp.npz")
    np.savez(temp, signature=signature, target=target_roi, roi=roi, local_affine=local_affine,
             shape=shape, affine=affine, spacing=spacing)
    temp.replace(cache)
    for path in (ncct_path, target_path, mask_path):
        EVAL.drop_file_cache(path)
    return target_roi, roi, local_affine, np.array(shape), affine, np.array(spacing)


def roi_mae_only(target, prediction, roi):
    # Use the voxel-error branch of E07 generation_metrics_roi_chunked.
    absolute = 0.0
    count = 0
    for start in range(0, target.shape[2], 24):
        z = slice(start, start + 24)
        mask = roi[:, :, z]
        true = np.clip(target[:, :, z], METRICS.HU_MIN, METRICS.HU_MAX)
        estimated = np.clip(prediction[:, :, z], METRICS.HU_MIN, METRICS.HU_MAX)
        absolute += float(np.abs((estimated - true)[mask]).sum(dtype=np.float64))
        count += int(mask.sum())
    if count == 0:
        raise ValueError("reference ROI contains no voxels")
    return {"roi_voxel_count": count, "roi_mae_hu": absolute / count}


def results_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def compute_case(args, output, key, ncct_path, target_path, mask, paths):
    base_signature = stat_token(ncct_path, target_path, mask)
    context = None
    ncct = nib.load(str(ncct_path), mmap=True)
    rows = []
    changed = False
    for name, path in paths.items():
        result_path = output / "case_cache" / name / f"{key}.json"
        signature = [COMMIT, args.mae_only, base_signature, stat_token(path)]
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        row = result.get("row", {}) if result.get("signature") == signature else {}
        need_roi = "roi_mae_hu" not in row
        need_whole = args.whole == name and "full_mae_hu" not in row
        if need_roi or need_whole:
            if not same_space(ncct, nib.load(str(path), mmap=True)):
                raise ValueError(f"Prediction is outside native NCCT space: {name}/{key}")
            prediction = canonical(path)
            if need_roi:
                if context is None:
                    context = reference_context(args.split, key, ncct_path, target_path, mask)
                target_roi, roi, local_affine, _, _, spacing = context
                local = EVAL.load_resampled(prediction, roi.shape, local_affine, order=1)
                if not np.isfinite(local).all():
                    raise ValueError(f"Non-finite reconstructed sCTA: {name}/{key}")
                metric = roi_mae_only if args.mae_only else METRICS.generation_metrics_roi_chunked
                row = {"model": name, "case_id": key, **metric(target_roi, local, roi),
                       **{f"grid_spacing_{axis}_mm": float(step) for axis, step in zip("xyz", spacing)}}
            if need_whole:
                _, shape, affine, _ = grid_for_ncct(ncct_path)
                target_full = EVAL.load_resampled(canonical(target_path), shape, affine, order=1)
                prediction_full = EVAL.load_resampled(prediction, shape, affine, order=1)
                whole = METRICS.generation_metrics_chunked(target_full, prediction_full, chunk_depth=24)
                row.update({f"full_{field}": whole[field] for field in FULL_KEYS})
                del target_full, prediction_full
            EVAL.atomic_json(result_path, {"signature": signature, "row": row})
            EVAL.drop_file_cache(path)
            changed = True
        if args.whole != name:
            row = {field: value for field, value in row.items() if not field.startswith("full_")}
        rows.append(row)
    return rows, changed


def collect(args, output, expected, directories, errors):
    rows, qc_rows = [], []
    changed_cases = 0
    ready = []
    for key, ncct_path, target_path, _ in expected:
        paths = {name: root / (key + CTA_SUFFIX) for name, root in directories.items()}
        mask = RUN / "reference_masks" / args.split / key / "aorta.nii.gz"
        qc_path = mask.with_name("qc.json")
        qc = json.loads(qc_path.read_text()) if qc_path.is_file() else {}
        status = qc.get("qc_status", qc.get("status", "PENDING"))
        record = {"case_id": key, "qc": status, "error": qc.get("error"), "mask": str(mask),
                  "volume_mm3": qc.get("volume_mm3"), "span_mm": qc.get("z_span_mm"),
                  "span_difference_mm": qc.get("z_span_difference_mm"),
                  "annotated_span_mm": qc.get("reference_metadata_aorta_z_span_mm"),
                  "continuity": qc.get("z_presence_within_span_ratio"),
                  "largest_component_fraction": qc.get("largest_component_voxel_fraction")}
        qc_rows.append(record)
        if qc.get("status") != "COMPLETE" or status != "PASS":
            continue
        if args.pending_predictions and any(not path.is_file() for path in paths.values()):
            continue
        if key not in errors:
            ready.append((record, (key, ncct_path, target_path, mask, paths)))
        else:
            record["evaluation_error"] = errors[key]

    def score(item):
        record, inputs = item
        try:
            case_rows, changed = compute_case(args, output, *inputs)
            return record, case_rows, changed, None
        except (OSError, ValueError, KeyError, ArithmeticError) as exc:
            return record, [], False, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record, case_rows, changed, error in pool.map(score, ready):
            rows.extend(case_rows)
            changed_cases += changed
            record["evaluation_error"] = error
            if error:
                key = record["case_id"]
                errors[key] = error
                print(f"{args.split} {key} evaluation error: {error}", flush=True)
    return rows, qc_rows, changed_cases


def summarize(args, output, directories, rows, qc_rows, began, pending, compute_seconds):
    results_csv(output / "case_qc.csv", qc_rows)
    if rows:
        results_csv(output / "case_metrics.csv", rows)
    complete = len(rows) == len(qc_rows) * len(directories)
    fields = ROI_KEYS[:1] if args.mae_only else ROI_KEYS
    phases = dict(args.previous_phases)
    phase = "roi_and_whole" if args.whole_from_val else ("whole_image" if args.whole else "roi")
    previous = phases.get(phase, {}) if args.watch else {}
    runtime = {"seconds": previous.get("seconds", 0) + time.monotonic() - began,
               "compute_and_io_seconds": previous.get("compute_and_io_seconds", 0) + compute_seconds,
               "peak_rss_gib": max(previous.get("peak_rss_gib", 0),
                                   resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)}
    phases[phase] = runtime
    summary = {
        "status": "COMPLETE" if complete else ("IN_PROGRESS" if pending else "PARTIAL"),
        "cohort": args.split, "expected_cases": len(qc_rows),
        "evaluation": "E07 local aorta proxy", "official_equivalent": False, "reference_commit": COMMIT,
        **runtime, "phases": phases, "whole_model": args.whole,
        "qc_counts": {state: sum(row["qc"] == state for row in qc_rows)
                      for state in sorted({row["qc"] for row in qc_rows})},
        "models": {},
    }
    for name, root in directories.items():
        selected = [row for row in rows if row["model"] == name]
        metrics = {field: float(np.mean([row[field] for row in selected])) for field in fields} if selected else {}
        if selected and args.whole == name:
            metrics.update({f"full_{field}": float(np.mean([row[f"full_{field}"] for row in selected]))
                            for field in FULL_KEYS})
        summary["models"][name] = {"cases": len(selected), "input_dir": str(root),
                                   "metrics": metrics if complete else None,
                                   "partial_case_means": metrics if not complete else None}
    if args.split == "val" and rows and not args.prediction_dir and not args.mae_only:
        key = "metrics" if complete else "partial_case_means"
        best = min(directories, key=lambda name: tuple(
            summary["models"][name][key][field] * direction
            for field, direction in zip(ROI_KEYS, (1, -1, -1))))
        summary["best_by_validation_roi_mae" if complete else "best_by_partial_validation_roi_mae"] = best
    EVAL.atomic_json(output / "summary.json", summary)


def evaluate(args):
    began = time.monotonic()
    directories = {name: all_predictions(args.split)[name] for name in args.models}
    if args.prediction_dir:
        directories = {"candidate": args.prediction_dir}
    expected = cases(args.split)
    output = args.output or RUN / "evaluation" / args.split / ("monitor" if args.mae_only else "formal")
    previous_summary = output / "summary.json"
    args.previous_phases = {}
    if previous_summary.is_file() and (args.whole or args.watch):
        previous = json.loads(previous_summary.read_text())
        phase_keys = ("seconds", "compute_and_io_seconds", "peak_rss_gib")
        args.previous_phases = previous.get("phases", {"roi": {key: previous[key] for key in phase_keys}})
    mask_summary = RUN / "reference_masks" / f"{args.split}_summary.json"
    errors = {}
    compute_seconds = 0.0
    while True:
        mark = time.monotonic()
        state = json.loads(mask_summary.read_text())["status"] if mask_summary.is_file() else None
        args.pending_predictions = args.prediction_ready is not None and not args.prediction_ready.is_file()
        pending = args.pending_predictions or (args.watch and state not in ("COMPLETE", "PARTIAL"))
        if args.whole_from_val and not args.whole:
            val_summary = RUN / "evaluation/val/formal/summary.json"
            selection = json.loads(val_summary.read_text()) if val_summary.is_file() else {}
            if selection.get("status") not in ("COMPLETE", "PARTIAL"):
                time.sleep(20)
                continue
            args.whole = selection.get("best_by_validation_roi_mae") or selection.get("best_by_partial_validation_roi_mae")
        rows, qc_rows, changed = collect(args, output, expected, directories, errors)
        compute_seconds += time.monotonic() - mark
        summarize(args, output, directories, rows, qc_rows, began, pending, compute_seconds)
        if changed or not pending:
            print(f"{args.split}: {len(rows) // len(directories)}/{len(expected)} common cases scored", flush=True)
        if not pending:
            return
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--prediction-dir", type=Path, help="Evaluate native outputs from a future candidate")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mae-only", action="store_true", help="Routine Val40 monitor without PSNR or SSIM")
    parser.add_argument("--whole", choices=(*MODELS, "candidate"), help="Also evaluate whole images for this model")
    parser.add_argument("--watch", action="store_true", help="Score completed cases while the mask queue runs")
    parser.add_argument("--prediction-ready", type=Path, help="Score candidates as inference writes outputs until this marker exists")
    parser.add_argument("--whole-from-val", action="store_true", help="Supplement Test200 for the Val40 winner")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1, help="Maximum concurrent case streams")
    args = parser.parse_args()
    if len(args.models) != len(set(args.models)):
        parser.error("--models contains duplicate names")
    if args.prediction_dir and args.output is None:
        parser.error("--prediction-dir requires a separate --output")
    if args.prediction_ready and not args.prediction_dir:
        parser.error("--prediction-ready requires --prediction-dir")
    if args.whole and (args.mae_only or args.whole not in (["candidate"] if args.prediction_dir else args.models)):
        parser.error("--whole requires formal metrics and a selected model")
    if args.whole_from_val and (args.split != "test" or not args.watch or args.mae_only or args.whole or
                                args.prediction_dir or set(args.models) != set(MODELS)):
        parser.error("--whole-from-val requires the watched formal Test200 evaluation of all candidates")
    evaluate(args)


if __name__ == "__main__":
    main()
