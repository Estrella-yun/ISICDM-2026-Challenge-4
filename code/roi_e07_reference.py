"""Adapt the pinned E07 mask builder to the local Val40 and old Test200 data."""
import argparse
import csv
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
E07 = PROJECT / "references/e07"
RUN = PROJECT / "runs/e07_roi"
SPLITS = {"val": (PROJECT / "data/train/训练验证/val", 40), "test": (PROJECT / "data/test", 200)}
PLAIN_SUFFIX = "_plain_0000.nii.gz"
CTA_SUFFIX = "_enhance.nii.gz"


def reference_module(name):
    sys.path.insert(0, str(E07 / "code"))
    return importlib.import_module(name)


def cases(split):
    folder, expected = SPLITS[split]
    plain = {p.name.removesuffix(PLAIN_SUFFIX): p for p in (folder / "plain").glob("*" + PLAIN_SUFFIX)}
    truth = {p.name.removesuffix(CTA_SUFFIX): p for p in (folder / "enhance").glob("*" + CTA_SUFFIX)}
    with (PROJECT / "data/train/selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        metadata = {row["id"]: row for row in csv.DictReader(stream) if row["split"] == split}
    if len(plain) != expected or plain.keys() != truth.keys() or not plain.keys() <= metadata.keys():
        raise ValueError(f"The fixed {split} cases, paired files and source metadata do not match")
    return [(key, plain[key], truth[key], metadata[key]) for key in sorted(plain)]


def import_mask(origin, destination, case_id, split):
    source = origin / split / case_id
    mask, qc = source / "aorta.nii.gz", source / "qc.json"
    target = destination / split / case_id / mask.name
    if target.is_file() or not (mask.is_file() and qc.is_file()):
        return False
    record = json.loads(qc.read_text(encoding="utf-8"))
    if (record.get("case_id") != case_id or record.get("role") != "reference" or
            record.get("source") != "paired_true_CTA_for_fixed_local_evaluation_reference_only" or
            record.get("segmenter_version") != "2.11.0" or record.get("segmenter_task") != "total" or
            record.get("roi_subset") != ["aorta"] or record.get("fast_3mm_model") is not True):
        raise ValueError(f"Reference provenance mismatch in {qc}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(".imported.nii.gz")
    shutil.copyfile(mask, temp)
    temp.replace(target)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=(*SPLITS, "both"), default="both")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--case-id", help="Process one case for a pilot or a targeted retry")
    parser.add_argument("--reuse-mask-root", type=Path)
    args = parser.parse_args()
    if version("TotalSegmentator") != "2.11.0":
        raise RuntimeError("The reference requires TotalSegmentator 2.11.0")
    builder = reference_module("build_aorta_reference_roi")
    builder.EXP = RUN
    builder.signal.signal(builder.signal.SIGTERM, builder.request_safe_stop)
    builder.signal.signal(builder.signal.SIGINT, builder.request_safe_stop)
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(RUN / "totalsegmentator_home"))
    os.environ.setdefault("TOTALSEG_WEIGHTS_PATH", str(RUN / "weights"))
    config = Path(os.environ["TOTALSEG_HOME_DIR"]) / "config.json"
    if not config.exists():
        builder.atomic_json(config, {"totalseg_id": "e07-local", "send_usage_stats": False, "prediction_counter": 0})
    import torch

    torch.set_num_threads(4)
    if args.device == "gpu":
        builder.limit_nnunet_file_workers()
    root = RUN / "reference_masks"
    started = time.monotonic()
    for split in SPLITS if args.split == "both" else [args.split]:
        cohort = cases(split)
        cohort = [case for case in cohort if args.case_id is None or case[0] == args.case_id]
        if not cohort:
            raise ValueError(f"Case {args.case_id} is outside {split}")
        lookup = {key: (target, metadata) for key, _, target, metadata in cohort}
        builder.input_path = lambda _split, key, _role: lookup[key][0]
        builder.case_metadata = lambda key: lookup[key][1]
        records = []
        for index, (key, _, target, _) in enumerate(cohort, start=1):
            if args.reuse_mask_root:
                imported = import_mask(args.reuse_mask_root, root, key, split)
                if imported:
                    print(f"Reused E07 CTA reference for {split}/{key}", flush=True)
            mark = time.monotonic()
            result = builder.run_one(split, key, "reference", args.device, True, root)
            records.append(result)
            print(json.dumps({
                "split": split, "progress": f"{index}/{len(cohort)}", "case_id": key,
                "status": result["status"], "qc": result.get("qc_status"), "error": result.get("error"),
                "segmentation_s": round(result.get("segmentation_elapsed_seconds", 0), 2),
                "elapsed_s": round(time.monotonic() - mark, 2),
                "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
                "peak_cuda_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if args.device == "gpu" else None,
            }, ensure_ascii=False), flush=True)
            if result["status"] == "FAILED":
                # Stop on an environment/weight error rather than repeat it over the cohort.
                error = result.get("error", "")
                if any(word in error.lower() for word in ("weight", "cuda", "no module", "certificate", "torch", "297", "298")):
                    raise RuntimeError(error)
            if builder.STOP_REQUESTED:
                break
        if args.case_id is None:
            builder.atomic_json(root / f"{split}_summary.json", {
                "expected": len(cohort), "processed": len(records),
                "qc_pass": sum(row.get("qc_status") == "PASS" for row in records),
                "qc_review": sum(row.get("qc_status") == "REVIEW" for row in records),
                "failed": sum(row["status"] == "FAILED" for row in records),
                "seconds_since_start": time.monotonic() - started, "device": args.device,
                "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
            })
        if builder.STOP_REQUESTED:
            return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
