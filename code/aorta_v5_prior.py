"""Cache V5 inference priors from NCCT alone in the fixed 2 mm RAS grid."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import find_objects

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


def load_resampled(image, shape, affine):
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    float_image = nib.Nifti1Image(data, image.affine)
    return np.asarray(resample_from_to(float_image, (shape, affine), order=1).dataobj, dtype=np.float32)


def build_prior(image, segment, device):
    # E07 geometry: preserve both endpoint centers on each canonical RAS axis.
    canonical = nib.as_closest_canonical(image)
    spacing = np.asarray(canonical.header.get_zooms()[:3], dtype=np.float64)
    extents = (np.array(canonical.shape) - 1) * spacing
    shape = tuple(max(1, round(float(extent) / 2.0) + 1) for extent in extents)
    output_spacing = np.divide(extents, np.maximum(np.asarray(shape) - 1, 1))
    output_spacing = np.where(np.asarray(shape) > 1, output_spacing, spacing)
    affine = canonical.affine.copy()
    affine[:3, :3] = affine[:3, :3] / spacing * output_spacing

    plain = load_resampled(canonical, shape, affine)
    predicted = segment(nib.Nifti1Image(plain, affine), output=None, task="total", roi_subset=["aorta"],
                        fast=True, nr_thr_resamp=1, nr_thr_saving=1, device=device, quiet=True,
                        no_derived_masks=True)
    if predicted.shape != plain.shape or not np.allclose(predicted.affine, affine, atol=1e-4, rtol=0):
        raise ValueError("NCCT prior geometry mismatch")
    mask = np.asanyarray(predicted.dataobj) > 0
    if mask.sum() < 32:
        crop = np.s_[:0, :0, :0]
    else:
        # Halo: six voxels for residual taper and another ten for input context.
        occupied = find_objects(mask, max_label=1)[0]
        crop = tuple(slice(max(0, part.start - 16), min(size, part.stop + 16))
                     for part, size in zip(occupied, mask.shape))
    offset = tuple(part.start or 0 for part in crop)
    return plain[crop].copy(), mask[crop].copy(), translated_affine(affine, offset)


def cache_prior(split, key, source, segment):
    from roi_e07_evaluate import EVAL, native_data, stat_token

    directory = V5 / "ncct_prior" / split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.npz"
    signature = json.dumps([PRIOR_VERSION, stat_token(source)])
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() == signature:
                return int(saved["mask"].sum()), True
    plain, mask, affine = build_prior(native_data(source), segment, "gpu")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez(temporary, signature=signature, plain=plain, mask=mask, affine=affine)
    temporary.replace(path)
    EVAL.drop_file_cache(source)
    return int(mask.sum()), False


class SerialPool:
    # nnU-Net uses this pool to collect file paths, which needs no workers.
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    @staticmethod
    def starmap(function, arguments):
        return [function(*argument) for argument in arguments]


def segment_one(source, output, device):
    from totalsegmentator.config import get_totalseg_dir, setup_nnunet
    import torch

    torch.set_num_threads(1)
    index = int(device.split(":")[1])
    torch.cuda.set_device(index)
    home = get_totalseg_dir()
    home.mkdir(parents=True, exist_ok=True)
    config = home / "config.json"
    if not config.exists():
        config.write_text(json.dumps({"totalseg_id": "cta-v5-local", "send_usage_stats": False,
                                      "statistics_disclaimer_shown": True, "prediction_counter": 0}))
    setup_nnunet()
    from nnunetv2.utilities import utils as nnunet_utils
    from totalsegmentator.python_api import totalsegmentator

    nnunet_utils.Pool = SerialPool
    plain, mask, affine = build_prior(nib.load(str(source)), totalsegmentator, device)
    np.savez(output, plain=plain, mask=mask, affine=affine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--split", choices=tuple(COHORT_ROOTS))
    source.add_argument("--input-file", type=Path)
    parser.add_argument("--output-cache", type=Path)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= shard < shards")
    if version("TotalSegmentator") != "2.11.0":
        raise RuntimeError("V5 requires TotalSegmentator 2.11.0")
    if args.input_file is not None:
        if args.output_cache is None:
            parser.error("--input-file requires --output-cache")
        segment_one(args.input_file, args.output_cache, args.device)
        return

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
