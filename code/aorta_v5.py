"""Train and run an NCCT-localized 3D HU and structure refiner for frozen V4 sCTA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby, product
import json
from pathlib import Path
import resource
import time

from isal import igzip
import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from aorta_v5_prior import COHORT_ROOTS, V4, V5, cohort, translated_affine
from cta_data import SEED, load_volume, pair_cache
from roi_e07_reference import CTA_SUFFIX, RUN as E07_RUN, cases
from robust_cta import FORMAT, PRECISION
from structure_cta import load_generator as load_v4
from train_cta import DEVICE, load_checkpoint, load_generator, save_checkpoint, setup_cuda, synthesize_grid
from validate_cta import native_hu_image, reconstruct_native

V2 = V4.parent / "cta_improved_v2"
PATCH = (32, 32, 40)
RECIPE = "aorta-v5-residual-3d-2mm-v1"
SCALES = (0.5, 1.0, 1.5)


def held_out_inputs(split, key):
    from roi_e07_evaluate import all_predictions

    directories = all_predictions(split)
    return [directories[version] / (key + CTA_SUFFIX) for version in ("v4", "v2")]


def npz_write(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.npz")
    np.savez(temporary, **fields)
    temporary.replace(path)


def array_from_grid(source, source_affine, shape, affine):
    transform = np.linalg.solve(source_affine, affine)
    return ndimage.affine_transform(source, transform[:3, :3], transform[:3, 3], output_shape=tuple(shape),
                                    output=np.float32, order=1, mode="constant", cval=0, prefilter=False)


def bounds(roi_shape, roi_affine, native_shape, native_affine):
    transform = np.linalg.solve(native_affine, roi_affine)
    ends = nib.affines.apply_affine(transform, np.array(np.meshgrid(
        *[(0, size - 1) for size in roi_shape], indexing="ij")).reshape(3, -1).T)
    start = np.maximum(np.floor(ends.min(axis=0)).astype(int) - 2, 0)
    stop = np.minimum(np.ceil(ends.max(axis=0)).astype(int) + 3, native_shape)
    return tuple(slice(a, b) for a, b in zip(start, stop)), translated_affine(native_affine, start)


def patch_change(old, old_affine, correction, correction_affine, scale):
    delta = array_from_grid(correction, correction_affine, old.shape, old_affine)
    new = np.clip(np.rint(old.astype(np.float32) + np.float32(scale) * delta), -32768, 32767).astype(np.int16)
    return new


def native_from_checkpoint(model, precision, fmt, original, header, compact, *,
                           device=DEVICE, canonical=True, batch=96, native_batch=24):
    synthetic = synthesize_grid(model, compact, precision, fmt, batch, device=device)
    image = np.empty(original.shape, dtype=np.int16)
    for slab, _, predicted in reconstruct_native(original, compact, synthetic, header, native_batch):
        image[slab] = predicted.short().cpu().numpy()
    native = native_hu_image(image, header)
    return nib.as_closest_canonical(native) if canonical else native


def soft_prior(distance):
    return np.clip(1 - distance / 6, 0, 1).astype(np.float32)


def features(plain, base, auxiliary, soft):
    return np.stack((np.clip(plain, -1000, 1500) / 400, np.clip(base, -1000, 1500) / 400,
                     np.clip(auxiliary - base, -600, 600) / 400, soft)).astype(np.float32)


def make_cache(split, key, source, generators=None, pair=None):
    from roi_e07_evaluate import EVAL, canonical, native_data, same_space, stat_token

    prior = V5 / "ncct_prior" / split / f"{key}.npz"
    dest = V5 / "patch_cache" / split / f"{key}.npz"
    held_out = None if split == "train" else held_out_inputs(split, key)
    target_path = COHORT_ROOTS[split] / "enhance" / (key + CTA_SUFFIX)
    sources = ([target_path, V4 / "generator_blend.pt", V2 / "generator_best.pt", pair]
               if split == "train" else held_out)
    signature = json.dumps([RECIPE, stat_token(prior, source, *sources)])
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as data:
            if data["signature"].item() == signature:
                return
    with np.load(prior, allow_pickle=False) as data:
        plain, mask, affine = (data[field] for field in ("plain", "mask", "affine"))
    if not mask.any():
        npz_write(dest, signature=signature, empty=True)
        return
    dist = ndimage.distance_transform_edt(~mask)
    soft = soft_prior(dist)
    if split == "train":
        original, header = load_volume(source)
        compact = np.load(pair, mmap_mode="r")[0]
        images = []
        for model, precision, fmt in generators:
            predicted = native_from_checkpoint(model, precision, fmt, original, header, compact)
            images.append(EVAL.load_resampled(predicted, plain.shape, affine, order=1))
        base, auxiliary = images
        target = EVAL.load_resampled(canonical(target_path), plain.shape, affine, order=1)
        supervision = {"target": target, "near": (dist <= 2.25).astype(np.float32), "anchors": np.argwhere(mask)}
    else:
        original = native_data(held_out[0])
        if not same_space(original, nib.load(str(source), mmap=True)):
            raise ValueError(f"V4 native sCTA geometry differs from {source}")
        base = EVAL.load_resampled(nib.as_closest_canonical(original), plain.shape, affine, order=1)
        auxiliary = EVAL.load_resampled(canonical(held_out[1]), plain.shape, affine, order=1)
        box, native_affine = bounds(plain.shape, affine, original.shape, original.affine)
        supervision = {"old_native": np.asanyarray(original.dataobj)[box].copy(), "native_affine": native_affine,
                       "native_bounds": np.array([(sl.start, sl.stop) for sl in box])}
    npz_write(dest, signature=signature, empty=False, inputs=features(plain, base, auxiliary, soft),
              base=base, affine=affine, **supervision)
    for path in sources:
        EVAL.drop_file_cache(path)
    if split != "train":
        return original


def prepare(split, watch=False, limit=None, shard=0, shards=1):
    tasks = cohort(split)[shard::shards][:limit]
    if split == "train":
        setup_cuda(SEED)
        models = ((load_v4(V4), PRECISION, FORMAT), load_generator(V2))
        from cta_data import split_cases

        fit, tune, _ = split_cases(V4)
        paired = {case.key: pair_cache(V4, case) for case in (*fit, *tune)}
    else:
        models, paired = None, {}
    done = 0
    while tasks:
        pending = []
        for key, source in tasks:
            if not (V5 / "ncct_prior" / split / f"{key}.npz").is_file():
                pending.append((key, source))
                continue
            began = time.monotonic()
            make_cache(split, key, source, models, paired.get(key))
            done += 1
            print(json.dumps({"stage": "patch_cache", "split": split, "case_id": key, "done": done,
                              "seconds": round(time.monotonic() - began, 2)}), flush=True)
        tasks = pending
        if tasks:
            if not watch:
                raise FileNotFoundError(f"Missing NCCT priors in {split}: {len(tasks)}")
            if not (V5 / f"prior_{split}_done").exists():
                time.sleep(10)
            else:
                raise FileNotFoundError(f"NCCT prior queue exited with {len(tasks)} cases absent in {split}")


class PatchDataset(Dataset):
    def __init__(self, per_case):
        self.paths = []
        self.empty_priors = []
        for key, _ in cohort("train"):
            path = V5 / "patch_cache" / "train" / f"{key}.npz"
            with np.load(path, allow_pickle=False) as data:
                (self.empty_priors if bool(data["empty"]) else self.paths).append(path)
        if not self.paths:
            raise ValueError("All training NCCT priors are empty")
        self.per_case = per_case

    def __len__(self):
        return len(self.paths) * self.per_case

    def __getitems__(self, indices):
        samples = []
        for case, group in groupby(indices, key=lambda index: index // self.per_case):
            with np.load(self.paths[case], allow_pickle=False) as disk:
                data = {key: disk[key] for key in ("anchors", "inputs", "base", "target", "near")}
            samples.extend(self.draw_patch(data) for _ in group)
        return samples

    @staticmethod
    def draw_patch(data):
        centers = data["anchors"]
        center = centers[np.random.randint(len(centers))] + np.random.randint(-5, 6, 3)
        upper = np.asarray(data["base"].shape)
        start = np.clip(center - np.array(PATCH) // 2, 0, np.maximum(upper - PATCH, 0))
        window = tuple(slice(left, left + size) for left, size in zip(start, PATCH))
        extra = [(0, max(0, size - extent)) for size, extent in zip(PATCH, upper)]
        into = np.pad(data["inputs"][(slice(None), *window)], [(0, 0), *extra])
        goals = np.stack([np.pad(data[name][window], extra) for name in ("base", "target", "near")])
        for axis in (0, 1):
            if np.random.random() < 0.5:
                into = np.flip(into, axis + 1)
                goals = np.flip(goals, axis + 1)
        return np.ascontiguousarray(into), np.ascontiguousarray(goals)


class CaseBatches:
    """Shuffle groups of six patches so each case read supplies several patches."""
    def __init__(self, data, batch):
        self.data = data
        self.batch = batch
        self.groups = [list(range(case * data.per_case + start, case * data.per_case + min(start + 6, data.per_case)))
                       for case in range(len(data.paths)) for start in range(0, data.per_case, 6)]

    def __len__(self):
        return (len(self.data) + self.batch - 1) // self.batch

    def __iter__(self):
        indices = [index for group in torch.randperm(len(self.groups)).tolist() for index in self.groups[group]]
        for start in range(0, len(indices), self.batch):
            yield indices[start:start + self.batch]


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        width = 16
        self.stem = nn.Conv3d(4, width, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Conv3d(width, width, 3, dilation=d, padding=d) for d in (1, 2, 3))
        self.head = nn.Conv3d(width, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs):
        hidden = F.silu(self.stem(inputs))
        for block in self.blocks:
            hidden = hidden + 0.5 * F.silu(block(hidden))
        return self.head(hidden).float().tanh() * 360 * inputs[:, 3:4]


def average_window(x):
    for kernel in ((7, 1, 1), (1, 7, 1), (1, 1, 7)):
        x = F.avg_pool3d(x, kernel, stride=1)
    return x


def weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1)


def loss_function(correction, goals):
    base, target, near = goals.split(1, dim=1)
    result = (base + correction).clamp(-1000, 3000) / 4000
    target = target.clamp(-1000, 3000) / 4000
    absolute = weighted_mean((result - target).abs(), near) * (4000 / 250)
    local = average_window(torch.cat((result, target, result.square(), target.square(), result * target), dim=1))
    mr, mt, rr, tt, rt = local.split(1, dim=1)
    variance = (rr - mr.square() + tt - mt.square()).clamp_min(0) * (343 / 342)
    covariance = (rt - mr * mt) * (343 / 342)
    ssim = ((2 * mr * mt + 0.01**2) * (2 * covariance + 0.03**2)) / (
        (mr.square() + mt.square() + 0.01**2) * (variance + 0.03**2))
    structure = weighted_mean(1 - ssim, near[:, :, 3:-3, 3:-3, 3:-3])
    grad_error = (result - target).diff(dim=-1).abs()
    axial = weighted_mean(grad_error, near[:, :, :, :, 1:] * near[:, :, :, :, :-1]) * (4000 / 250)
    return absolute + 0.9 * structure + 0.15 * axial


@torch.inference_mode()
def correct(model, inputs, *, device=DEVICE):
    image = torch.from_numpy(inputs[None]).to(device, memory_format=torch.channels_last_3d)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(image)[0, 0].cpu().numpy()


def val_reference():
    from roi_e07_evaluate import EVAL, canonical, reference_context, roi_mae_only, stat_token

    previous = V4.parent / "e07_roi" / "evaluation/val/formal/case_cache/v4"
    for key, plain, target, _ in cases("val"):
        dest = V5 / "validation_monitor" / f"{key}.npz"
        mask = E07_RUN / "reference_masks" / "val" / key / "aorta.nii.gz"
        qc = json.loads(mask.with_name("qc.json").read_text())
        if qc.get("qc_status") != "PASS":
            raise ValueError(f"Val40 QC failure: {key}")
        prediction = held_out_inputs("val", key)[0]
        signature = json.dumps([RECIPE, stat_token(plain, target, mask, prediction)])
        if dest.is_file():
            with np.load(dest, allow_pickle=False) as data:
                if data["signature"].item() == signature:
                    continue
        truth, roi, eval_aff, *_ = reference_context("val", key, plain, target, mask)
        base = EVAL.load_resampled(canonical(prediction), roi.shape, eval_aff, order=1)
        previous_mae = json.loads((previous / f"{key}.json").read_text())["row"]["roi_mae_hu"]
        if abs(roi_mae_only(truth, base, roi)["roi_mae_hu"] - previous_mae) > 1e-6:
            raise ValueError(f"Frozen validation baseline provenance changed: {key}")
        npz_write(dest, signature=signature, truth=truth, roi=roi, eval_aff=eval_aff, base=base)


def monitor_projection(key):
    with np.load(V5 / "validation_monitor" / f"{key}.npz", allow_pickle=False) as data:
        roi, truth, eval_aff, base = (data[field] for field in ("roi", "truth", "eval_aff", "base"))
    with np.load(V5 / "patch_cache/val" / f"{key}.npz", allow_pickle=False) as data:
        if data["empty"]:
            return (truth[roi], base[roi], None, None, None, None)
        old, native_aff, affine = (data[field] for field in ("old_native", "native_affine", "affine"))
    # Sample only native voxels needed by linear interpolation at E07 ROI voxels.
    # Rounding is applied to those native voxels before interpolation, as at export.
    native = nib.affines.apply_affine(np.linalg.solve(native_aff, eval_aff), np.argwhere(roi))
    valid = np.flatnonzero(((native >= 0) & (native <= np.asarray(old.shape) - 1)).all(axis=1))
    native = native[valid]
    lower = np.floor(native).astype(np.int32)
    fraction = native - lower
    to_correction = np.linalg.solve(affine, native_aff)
    old_values, points, weights = [], [], []
    for corner in product((0, 1), repeat=3):
        indices = np.minimum(lower + corner, np.asarray(old.shape) - 1)
        old_values.append(old[tuple(indices.T)])
        points.append(nib.affines.apply_affine(to_correction, indices).T)
        weights.append(np.prod(np.where(corner, fraction, 1.0 - fraction), axis=1))
    return (truth[roi], base[roi], valid, np.asarray(old_values, dtype=np.float32),
            np.concatenate(points, axis=1), np.asarray(weights, dtype=np.float64))


def monitor_case(projection, correction):
    truth, base, valid, old, points, weights = projection
    target = np.clip(truth, -1000, 3000)
    if correction is None:
        return [float(np.abs(np.clip(base, -1000, 3000) - target).mean(dtype=np.float64))] * len(SCALES)
    displacement = ndimage.map_coordinates(correction, points, order=1, mode="constant", cval=0,
                                             prefilter=False).reshape(old.shape)
    scores = []
    for gain in SCALES:
        refined = np.clip(np.rint(old + np.float32(gain) * displacement), -32768, 32767) - old
        prediction = base.copy()
        prediction[valid] += np.sum(refined * weights, axis=0).astype(np.float32)
        scores.append(float(np.abs(np.clip(prediction, -1000, 3000) - target).mean(dtype=np.float64)))
    return scores


def monitor(model, projections):
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = []
        for key, _ in cohort("val"):
            with np.load(V5 / "patch_cache/val" / f"{key}.npz", allow_pickle=False) as data:
                correction = None if data["empty"] else correct(model, data["inputs"])
            futures.append(pool.submit(monitor_case, projections[key], correction))
        return np.asarray([item.result() for item in futures]).mean(axis=0)


def train(args):
    from roi_e07_evaluate import EVAL

    setup_cuda(SEED)
    data = PatchDataset(args.patches)
    val_reference()
    with ThreadPoolExecutor(max_workers=3) as pool:
        keys = [key for key, _ in cohort("val")]
        projections = dict(zip(keys, pool.map(monitor_projection, keys)))
    loader = DataLoader(data, batch_sampler=CaseBatches(data, args.batch), num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    model = Refiner().to(DEVICE, memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=8e-5)
    history, best, best_epoch = [], float("inf"), 0
    latest = V5 / "refiner_last.pt"
    if latest.is_file() and not args.smoke:
        state = load_checkpoint(latest)
        if state["recipe"] != RECIPE or state["config"] != vars(args):
            raise ValueError("Resume requires the original V5 training parameters")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
    total_steps = len(loader)
    print(json.dumps({"stage": "training_start", "training_cases": len(data.paths),
                      "empty_priors": [path.stem for path in data.empty_priors], "steps_per_epoch": total_steps,
                      "parameters": sum(param.numel() for param in model.parameters()), "config": vars(args)}), flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        accum = torch.zeros((), device=DEVICE)
        for step, (inputs, goals) in enumerate(loader, start=1):
            inputs = inputs.to(DEVICE, non_blocking=True, memory_format=torch.channels_last_3d)
            goals = goals.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                correction = model(inputs)
            loss = loss_function(correction, goals)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            accum += loss.detach()
            if step in (1, total_steps) or step % 10 == 0:
                print(json.dumps({"stage": "train_step", "epoch": epoch, "step": step, "steps": total_steps,
                                  "loss": float(loss.detach()), "grad_norm": float(grad), "seconds": time.monotonic() - started,
                                  "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3}), flush=True)
            if args.smoke:
                return
        scheduler.step()
        model.eval()
        scores = monitor(model, projections)
        best_index = int(np.argmin(scores))
        score, gain = float(scores[best_index]), SCALES[best_index]
        improved = score < best - 0.025
        if improved:
            best, best_epoch = score, epoch
        entry = {"epoch": epoch, "train_loss": float(accum / total_steps), "val_roi_mae_hu": score,
                 "gains": dict(zip(map(str, SCALES), map(float, scores))), "selected_gain": gain,
                 "best_epoch": best_epoch, "seconds": time.monotonic() - started,
                 "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
                 "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}
        history.append(entry)
        state = {"recipe": RECIPE, "config": vars(args), "model": model.state_dict(), "history": history,
                 "best": best, "best_epoch": best_epoch, "gain": gain}
        if improved:
            save_checkpoint(V5 / "refiner_best.pt", state)
        save_checkpoint(latest, {**state, "scheduler": scheduler.state_dict(), "optimizer": optimizer.state_dict(),
                                 "cpu_rng": torch.get_rng_state()})
        EVAL.atomic_json(V5 / "training_history.json", {"history": history, "best_epoch": best_epoch})
        print(json.dumps({"stage": "train_epoch", **entry, "eta_max_seconds":
                          float(np.median([row["seconds"] for row in history[-3:]])) * (args.epochs - epoch)}), flush=True)
        if epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
            print(json.dumps({"stage": "early_stop", "epoch": epoch, "best_epoch": best_epoch}), flush=True)
            break
    EVAL.atomic_json(V5 / "training_complete.json", {"epochs": len(history), "best_epoch": best_epoch, "best_roi_mae_hu": best})


def infer(split, destination, watch, limit):
    setup_cuda(SEED)
    checkpoint = V5 / "refiner_best.pt"
    state = load_checkpoint(checkpoint)
    model = Refiner().to(DEVICE, memory_format=torch.channels_last_3d).eval()
    model.load_state_dict(state["model"])
    destination.mkdir(parents=True, exist_ok=True)
    tasks = cohort(split)[:limit]
    if split == "test" and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(infer_stream, split, destination, watch, tasks[i::2], model, state["gain"], checkpoint, i)
                    for i in range(2)]
            for job in jobs:
                job.result()
    else:
        infer_stream(split, destination, watch, tasks, model, state["gain"], checkpoint, 0)


def infer_stream(split, destination, watch, tasks, model, gain, checkpoint, stream_id):
    from roi_e07_evaluate import EVAL, native_data, stat_token

    done = 0
    while tasks:
        pending = []
        for key, source in tasks:
            cache = V5 / "patch_cache" / split / f"{key}.npz"
            image = None
            if not cache.is_file():
                if not (V5 / "ncct_prior" / split / f"{key}.npz").is_file():
                    pending.append((key, source))
                    continue
                image = make_cache(split, key, source)
            mark = time.monotonic()
            path = destination / (key + CTA_SUFFIX)
            base = held_out_inputs(split, key)[0]
            signature = stat_token(checkpoint, source, cache, base)
            record = V5 / "inference_provenance" / split / f"{key}.json"
            if path.is_file() and record.is_file() and json.loads(record.read_text()) == signature:
                done += 1
                continue
            with np.load(cache, allow_pickle=False) as data:
                empty = bool(data["empty"])
                if not empty:
                    delta = correct(model, data["inputs"])
                    corrected = patch_change(data["old_native"], data["native_affine"], delta, data["affine"], gain)
                    window = tuple(slice(*pair) for pair in data["native_bounds"].tolist())
            temp = path.with_name(f".{path.name}.tmp")
            if temp.is_file() or temp.is_symlink():
                temp.unlink()
            if empty:
                temp.symlink_to(base.resolve())
            else:
                if image is None:
                    image = native_data(base)
                array = np.array(image.dataobj, dtype=np.int16, copy=True)
                array[window] = corrected
                output = nib.Nifti1Image(array, image.affine, image.header)
                output.set_data_dtype(np.int16)
                output.header.set_slope_inter(1, 0)
                with igzip.open(temp, "wb", compresslevel=1) as stream:
                    output.to_file_map({"image": nib.FileHolder(fileobj=stream)})
            temp.replace(path)
            EVAL.atomic_json(record, signature)
            done += 1
            print(json.dumps({"stage": "inference", "case_id": key, "split": split, "done": done,
                              "stream": stream_id, "fallback_v4": empty, "seconds": time.monotonic() - mark}), flush=True)
        tasks = pending
        if tasks:
            if not watch:
                raise FileNotFoundError(f"Missing {len(tasks)} {split} prediction caches")
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--split", choices=("train", "val", "test"), required=True)
    prep.add_argument("--watch", action="store_true")
    prep.add_argument("--limit", type=int)
    prep.add_argument("--shard", type=int, default=0)
    prep.add_argument("--shards", type=int, default=1)
    fit = stages.add_parser("train")
    fit.add_argument("--epochs", type=int, default=24)
    fit.add_argument("--min-epochs", type=int, default=10)
    fit.add_argument("--patience", type=int, default=6)
    fit.add_argument("--batch", type=int, default=32)
    fit.add_argument("--patches", type=int, default=8)
    fit.add_argument("--workers", type=int, default=4)
    fit.add_argument("--smoke", action="store_true")
    prediction = stages.add_parser("infer")
    prediction.add_argument("--split", choices=("val", "test"), required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--watch", action="store_true")
    prediction.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        if not 0 <= args.shard < args.shards:
            parser.error("Require 0 <= shard < shards")
        prepare(args.split, args.watch, args.limit, args.shard, args.shards)
    elif args.stage == "train":
        train(args)
    else:
        infer(args.split, args.output, args.watch, args.limit)


if __name__ == "__main__":
    main()
