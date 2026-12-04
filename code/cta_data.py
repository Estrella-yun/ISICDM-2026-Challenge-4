"""Load aligned CT/CTA pairs and cache the grids used for training."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from isal import igzip
import nibabel as nib
import numpy as np
from openpyxl import load_workbook
from scipy.ndimage import zoom
from sklearn.model_selection import StratifiedGroupKFold


DATA_ROOT = Path("/root/bs/data/train")
IN_PLANE_SIZE = 256
AXIAL_MM = 1.5
HU_MIN, HU_MAX = -1024.0, 1200.0
HU_SCALE = 500.0
SEED = 3107
PLAIN_SUFFIX = "_plain_0000.nii.gz"
ENHANCE_SUFFIX = "_enhance.nii.gz"
LAS = nib.orientations.axcodes2ornt(("L", "A", "S"))


@dataclass(frozen=True)
class Case:
    key: str
    patient_group: str
    split: str
    label: int
    plain: str
    enhance: str


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def discover_cases(root, seed):
    workbook = load_workbook(root / "主动脉配准数据400例_标签.xlsx", read_only=True, data_only=True)
    try:
        rows = iter(workbook["病例标签"].values)
        headings = next(rows)
        labels = {}
        for row in rows:
            record = dict(zip(headings, row))
            key = record["病例ID"]
            if key in labels:
                raise ValueError(f"Duplicate case ID in workbook: {key}")
            labels[key] = record
    finally:
        workbook.close()

    cases = []
    for split, workbook_split in (("train", "训练集"), ("val", "验证集")):
        directory = root / "训练验证" / split
        plain = {p.name.removesuffix(PLAIN_SUFFIX): p for p in (directory / "plain").glob("*" + PLAIN_SUFFIX)}
        enhance = {p.name.removesuffix(ENHANCE_SUFFIX): p for p in (directory / "enhance").glob("*" + ENHANCE_SUFFIX)}
        if not plain or plain.keys() != enhance.keys():
            raise ValueError(f"Missing CT/CTA pairs in {directory}")
        expected = {key for key, row in labels.items() if row["数据集"] == workbook_split}
        if plain.keys() != expected:
            raise ValueError(f"The case IDs in {directory} do not match the workbook split")
        for key, path in sorted(plain.items()):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
                raise ValueError(f"Invalid case ID: {key!r}")
            label = labels[key]["二分类标签"]
            patient = labels[key]["患者分组ID"]
            if label not in (0, 1) or not patient:
                raise ValueError(f"Incomplete label for {key}")
            cases.append(Case(key, str(patient), split, int(label), str(path), str(enhance[key])))

    training = [case for case in cases if case.split == "train"]
    held_out = [case for case in cases if case.split == "val"]
    training_groups = {case.patient_group for case in training}
    if training_groups.intersection(case.patient_group for case in held_out):
        raise ValueError("Patient group occurs in both official splits")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit, tune = next(splitter.split(training, [c.label for c in training], [c.patient_group for c in training]))
    return cases, [training[i].key for i in fit], [training[i].key for i in tune]


def load_volume(path):
    """Return intensities in axial slice order and the original NIfTI header."""
    path = Path(path)
    opener = igzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as stream:
        header = nib.Nifti1Header.from_fileobj(stream)
        shape = header.get_data_shape()
        if len(shape) != 3 or any(d < 2 for d in shape):
            raise ValueError(f"Expected a 3D NIfTI volume: {path}")
        stream.seek(int(header.get_data_offset()))
        dtype = header.get_data_dtype()
        count = int(np.prod(shape))
        data = np.frombuffer(stream.read(count * dtype.itemsize), dtype=dtype, count=count).reshape(shape, order="F")
    slope, intercept = header.get_slope_inter()
    if slope is not None and (slope, intercept) != (1.0, 0.0):
        data = data.astype(np.float32) * slope + intercept
    transform = nib.orientations.ornt_transform(nib.orientations.io_orientation(header.get_best_affine()), LAS)
    return nib.orientations.apply_orientation(data, transform).transpose(2, 1, 0), header


def axial_indices(header, depth):
    orientation = nib.orientations.io_orientation(header.get_best_affine())
    slice_axis = int(np.flatnonzero(orientation[:, 0] == 2)[0])
    spacing = float(header.get_zooms()[slice_axis])
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Invalid axial spacing")
    samples = min(depth, int(np.ceil((depth - 1) * spacing / AXIAL_MM)) + 1)
    return np.rint(np.linspace(0, depth - 1, samples)).astype(np.int32)


def compact_volume(volume, indices):
    sampled = volume[indices]
    if sampled.shape[1:] == (2 * IN_PLANE_SIZE, 2 * IN_PLANE_SIZE):
        total = sampled[:, ::2, ::2].astype(np.float32)
        total += sampled[:, 1::2, ::2]
        total += sampled[:, ::2, 1::2]
        total += sampled[:, 1::2, 1::2]
        downsampled = 0.25 * total
    else:
        downsampled = zoom(
            sampled.astype(np.float32),
            (1.0, IN_PLANE_SIZE / sampled.shape[1], IN_PLANE_SIZE / sampled.shape[2]),
            order=1,
            mode="nearest",
            grid_mode=True,
            prefilter=False,
        )
    if not np.isfinite(downsampled).all():
        raise ValueError("The source image contains non-finite HU values")
    return np.rint(np.clip(downsampled, HU_MIN, HU_MAX)).astype(np.int16)


def pair_cache(run, case):
    return run / "paired_grids" / case.split / (case.key + ".npy")


def source_signature(case):
    return [[Path(path).stat().st_size, Path(path).stat().st_mtime_ns] for path in (case.plain, case.enhance)]


def prepare_case(run, case):
    output = pair_cache(run, case)
    if output.is_file():
        return
    plain, header = load_volume(case.plain)
    indices = axial_indices(header, len(plain))
    reduced_plain = compact_volume(plain, indices)
    del plain
    enhance, target_header = load_volume(case.enhance)
    if header.get_data_shape() != target_header.get_data_shape() or not np.allclose(
        header.get_best_affine(), target_header.get_best_affine(), atol=1e-4, rtol=0,
    ):
        raise ValueError(f"Paired images are on different grids: {case.key}")
    reduced_cta = compact_volume(enhance, indices)
    temp = output.with_suffix(".npy.tmp")
    with temp.open("wb") as stream:
        np.save(stream, np.stack((reduced_plain, reduced_cta)), allow_pickle=False)
    temp.replace(output)


def prepare(root, run, seed, workers):
    cases, fit, tune = discover_cases(root, seed)
    run.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": seed,
        "in_plane_size": IN_PLANE_SIZE,
        "axial_spacing_mm": AXIAL_MM,
        "cases": [asdict(case) for case in cases],
        "fit": fit,
        "tune": tune,
        "source_signature": {case.key: source_signature(case) for case in cases},
    }
    manifest_file = run / "data_manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError("Data or split changed; use a new run directory for the revised data")
    write_json(manifest_file, manifest)
    for split in ("train", "val"):
        (run / "paired_grids" / split).mkdir(parents=True, exist_ok=True)
    print(f"Paired volumes: {len(fit)} fitting, {len(tune)} tuning, {len(cases) - len(fit) - len(tune)} held-out validation", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        completed = as_completed(pool.submit(prepare_case, run, case) for case in cases)
        for i, work in enumerate(completed, 1):
            work.result()
            if i == len(cases) or i % 20 == 0:
                print(f"Prepared {i}/{len(cases)} paired volumes", flush=True)


def split_cases(run):
    manifest = json.loads((run / "data_manifest.json").read_text())
    cases = {data["key"]: Case(**data) for data in manifest["cases"]}
    fit = [cases[key] for key in manifest["fit"]]
    tune = [cases[key] for key in manifest["tune"]]
    validation = [case for case in cases.values() if case.split == "val"]
    return fit, tune, validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    prepare(args.data.resolve(), args.run.resolve(), args.seed, args.workers)
