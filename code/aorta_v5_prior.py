"""Cache V5 inference priors from NCCT alone in the fixed 2 mm RAS grid."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from roi_e07_evaluate import EVAL, canonical, grid_for_ncct, stat_token
from roi_e07_reference import PLAIN_SUFFIX, PROJECT, RUN as E07_RUN, SPLITS, reference_module

V5 = PROJECT / "runs/cta_aorta_v5"
V4 = PROJECT / "runs/cta_structure_v4"
PRIOR_VERSION = "totalsegmentator-2.11.0-aorta-fast-on-E07-2mm-NCCT-v1"
COHORT_ROOTS = {"train": PROJECT / "data/train/训练验证/train", **{split: info[0] for split, info in SPLITS.items()}}
COUNTS = {"train": 160, "val": 40, "test": 200}


def cohort(split):
    paths = sorted((COHORT_ROOTS[split] / "plain").glob("*" + PLAIN_SUFFIX))
    if len(paths) != COUNTS[split]:
        raise ValueError(f"Expected {COUNTS[split]} plain CT scans in {split}, found {len(paths)}")
    return [(path.name.removesuffix(PLAIN_SUFFIX), path) for path in paths]


def translated_affine(affine, offset):
    local = affine.copy()
    local[:3, 3] = (affine @ np.asarray([*offset, 1.0]))[:3]
    return local


def cache_prior(split, key, source, segment):
    directory = V5 / "ncct_prior" / split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.npz"
    signature = json.dumps([PRIOR_VERSION, stat_token(source)])
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() == signature:
                return int(saved["mask"].sum()), True

    _, shape, affine, _ = grid_for_ncct(source)
    plain = EVAL.load_resampled(canonical(source), shape, affine, order=1)
    prediction = segment(nib.Nifti1Image(plain, affine), output=None, task="total", roi_subset=["aorta"],
                         fast=True, nr_thr_resamp=1, nr_thr_saving=1, device="gpu", quiet=True,
                         no_derived_masks=True)
    if prediction.shape != plain.shape or not np.allclose(prediction.affine, affine, atol=1e-4, rtol=0):
        raise ValueError(f"NCCT prior geometry mismatch: {split}/{key}")
    mask = np.asanyarray(prediction.dataobj) > 0
    count = int(mask.sum())
    # Six voxels of correction taper and another ten of input context.
    if count >= 32:
        crop = EVAL.roi_bbox(mask, halo=16)
        offset = tuple(part.start for part in crop)
    else:
        crop = np.s_[:0, :0, :0]
        offset = (0, 0, 0)
        count = 0
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez(temporary, signature=signature, plain=plain[crop], mask=mask[crop],
             affine=translated_affine(affine, offset))
    temporary.replace(path)
    EVAL.drop_file_cache(source)
    return count, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(COHORT_ROOTS), required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= shard < shards")
    if version("TotalSegmentator") != "2.11.0":
        raise RuntimeError("V5 requires TotalSegmentator 2.11.0")
    os.environ.setdefault("TOTALSEG_WEIGHTS_PATH", str(E07_RUN / "weights"))
    location = V5 / "totalseg_home" / str(args.shard)
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(location))
    builder = reference_module("build_aorta_reference_roi")
    if not (location / "config.json").is_file():
        builder.atomic_json(location / "config.json", {"totalseg_id": "cta-v5-local", "send_usage_stats": False, "prediction_counter": 0})
    import torch

    torch.set_num_threads(1)
    builder.limit_nnunet_file_workers()
    from totalsegmentator.python_api import totalsegmentator

    assigned = cohort(args.split)[args.shard::args.shards][:args.limit]
    for key, source in assigned:
        began = time.monotonic()
        count, reused = cache_prior(args.split, key, source, totalsegmentator)
        print(json.dumps({"split": args.split, "case_id": key, "prior_voxels": count, "reused": reused,
                          "seconds": round(time.monotonic() - began, 2)}), flush=True)


if __name__ == "__main__":
    main()
