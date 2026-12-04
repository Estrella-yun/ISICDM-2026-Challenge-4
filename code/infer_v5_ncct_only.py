"""Synthesize native-space V5 CTA from NCCT and the three frozen generators."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from aorta_v5 import (RECIPE, Refiner, bounds, correct, features, native_from_checkpoint,
                      patch_change, soft_prior)
from aorta_v5_prior import load_resampled
from cta_data import SEED, axial_indices, compact_volume, load_volume
from robust_cta import FORMAT, PRECISION
from structure_cta import load_generator_weight as load_v4
from train_cta import load_checkpoint, load_generator_weight as load_v2, setup_cuda
from validate_cta import write_native_nifti


def build_case_prior(source, python, device):
    script = Path(__file__).with_name("aorta_v5_prior.py")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    home = Path(env.get("TOTALSEG_HOME_DIR", Path.home() / ".totalsegmentator"))
    env.setdefault("TOTALSEG_WEIGHTS_PATH", str(home / "nnunet" / "results"))
    with TemporaryDirectory(prefix="v5-prior-") as directory:
        # Private config per child; the downloaded model weights are shared.
        env["TOTALSEG_HOME_DIR"] = directory
        cache = Path(directory) / "prior.npz"
        subprocess.run([python, str(script), "--input-file", str(source), "--output-cache", str(cache),
                        "--device", f"gpu:{device.index}"], check=True, env=env)
        with np.load(cache, allow_pickle=False) as data:
            return data["plain"], data["mask"], data["affine"]


def synthesize_case(source, destination, v2, v4, refiner, gain, device, totalseg_python):
    plain_roi, mask, roi_affine = build_case_prior(source, totalseg_python, device)
    native_ncct, header = load_volume(source)
    compact = compact_volume(native_ncct, axial_indices(header, len(native_ncct)))
    base = native_from_checkpoint(v4, PRECISION, FORMAT, native_ncct, header, compact,
                                  device=device, canonical=False)
    if mask.any():
        auxiliary = native_from_checkpoint(*v2, native_ncct, header, compact, device=device, canonical=False)
        base_roi = load_resampled(nib.as_closest_canonical(base), mask.shape, roi_affine)
        auxiliary_roi = load_resampled(nib.as_closest_canonical(auxiliary), mask.shape, roi_affine)
        del auxiliary
        prior_weight = soft_prior(ndimage.distance_transform_edt(~mask))
        residual = correct(refiner, features(plain_roi, base_roi, auxiliary_roi, prior_weight), device=device)
        box, local_affine = bounds(mask.shape, roi_affine, base.shape, base.affine)
        native_hu = np.asanyarray(base.dataobj)
        native_hu[box] = patch_change(native_hu[box], local_affine, residual, roi_affine, gain)
    write_native_nifti(destination, base)


def output_name(path):
    name = path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.name[:-4]
    return name.removesuffix("_plain_0000") + "_enhance.nii.gz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--v2-weight", type=Path, required=True)
    parser.add_argument("--v4-weight", type=Path, required=True)
    parser.add_argument("--v5-weight", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", help="CUDA device such as cuda:0 or cuda:1")
    parser.add_argument("--totalseg-python", default=sys.executable, help="Python in the optional separate TotalSegmentator environment")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("--device must name an available CUDA device, such as cuda:0")
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= shard < shards")
    if not args.input_dir.is_dir() or args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Use an existing input directory and a separate output directory")
    sources = sorted(path for path in args.input_dir.iterdir()
                     if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")))
    names = [output_name(path) for path in sources]
    if not sources or len(set(names)) != len(names):
        parser.error("Use at least one NCCT NIfTI and unique output names")

    torch.cuda.set_device(device)
    setup_cuda(SEED, device=device)
    v2 = load_v2(args.v2_weight, device=device)
    v4 = load_v4(args.v4_weight, device=device)
    state = load_checkpoint(args.v5_weight)
    if state["recipe"] != RECIPE:
        raise ValueError(f"Unsupported V5 recipe: {state['recipe']}")
    refiner = Refiner().to(device, memory_format=torch.channels_last_3d).eval()
    refiner.load_state_dict(state["model"])
    gain = float(state["gain"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source, name in zip(sources[args.shard::args.shards], names[args.shard::args.shards]):
        destination = args.output_dir / name
        synthesize_case(source, destination, v2, v4, refiner, gain, device, args.totalseg_python)
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
