"""Train the acquisition-robust CTA synthesis and two-view classifier."""

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys
import time
from zlib import crc32

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from cta_data import HU_MAX, HU_MIN, HU_SCALE, LAS, SEED, pair_cache, split_cases, write_json
from cta_models import CaseClassifier, SliceGenerator
from train_cta import (
    DEVICE, PairedSlices, amp, augment_volume, calibrate_logits, classifier_input, commit_epoch,
    early_stop, initialize_fit, load_checkpoint, loader, remaining_seconds, save_checkpoint,
    setup_cuda, synthesize_grid,
)


LOGGER = logging.getLogger(__name__)
BACKBONE_V1 = Path("/root/bs/runs/cta_baseline_v1")
BACKBONE_V2 = Path("/root/bs/runs/cta_improved_v2")
PRECISION = "bf16"
FORMAT = torch.contiguous_format
VIEWS = ("global", "local")
VIEW_SHAPE = (112, 128, 128)
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
RECALL_TARGET = 0.80


class GeneratorBlend(nn.Module):
    def __init__(self, anchor, adapted, weight):
        super().__init__()
        self.anchor = anchor if weight < 1 else None
        self.adapted = adapted if weight > 0 else None
        self.weight = weight

    def forward(self, inputs):
        if self.anchor is None:
            return self.adapted(inputs)
        if self.adapted is None:
            return self.anchor(inputs)
        return self.anchor(inputs).lerp(self.adapted(inputs), self.weight)


def generator_model(weights, *, device=DEVICE):
    model = SliceGenerator().to(device).eval()
    model.load_state_dict(weights)
    return model


@torch.inference_mode()
def choose_generator(run, source, tune, batch, workers):
    path = run / "generator_blend.pt"
    anchor_checkpoint = source / "generator_best.pt"
    fitted_checkpoint = run / "generator_best.pt"
    signature = {"anchor_mtime_ns": anchor_checkpoint.stat().st_mtime_ns,
                 "adapted_mtime_ns": fitted_checkpoint.stat().st_mtime_ns}
    if path.exists():
        state = load_checkpoint(path)
        if state["signature"] != signature:
            raise ValueError("The generator candidates changed after choosing the blend")
        return

    anchor = load_checkpoint(anchor_checkpoint)["model"]
    adapted = load_checkpoint(fitted_checkpoint)["model"]
    original, candidate = generator_model(anchor), generator_model(adapted)
    errors = {}
    for acquisition in ("native", "coarse"):
        sums = np.zeros((len(BLEND_WEIGHTS), 2))
        voxels = soft_voxels = 0
        batches = loader(PairedSlices(run, tune, 24, False, acquisition), batch, workers, False)
        for plain, reference in batches:
            plain = plain.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
            reference = reference.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
            center = plain[:, 2:3]
            soft = (center > -0.4) & (center < 0.6)
            with amp(PRECISION):
                first, second = original(plain), candidate(plain)
            for i, weight in enumerate(BLEND_WEIGHTS):
                predicted = first.lerp(second, weight).clamp_(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE)
                error = (predicted - reference).abs()
                sums[i] += torch.stack((error.sum(), (error * soft).sum())).cpu().numpy()
            voxels += reference.numel()
            soft_voxels += soft.sum().item()
        errors[acquisition] = (sums * HU_SCALE / np.asarray((voxels, max(1, soft_voxels)))).tolist()
    scores = 0.55 * np.asarray(errors["native"]) + 0.45 * np.asarray(errors["coarse"])
    weighted = scores @ np.asarray((0.7, 0.3))
    selected = int(np.argmin(weighted))
    weight = BLEND_WEIGHTS[selected]
    save_checkpoint(path, {"v3_fraction": weight, "anchor": anchor, "adapted": adapted, "signature": signature})
    write_json(run / "generator_selection.json", {"weights": list(BLEND_WEIGHTS), "tune_scores": weighted.tolist(),
                                                  "paired_mae": errors, "v3_fraction": weight})
    LOGGER.info("Selected V3 generator fraction %.2f, clean/coarse tuning score %.2f HU", weight, weighted[selected])


def load_blend(run):
    state = load_checkpoint(run / "generator_blend.pt")
    weight = state["v3_fraction"]
    anchor = generator_model(state["anchor"]) if weight < 1 else None
    adapted = generator_model(state["adapted"]) if weight > 0 else None
    return GeneratorBlend(anchor, adapted, weight).eval()


def crop_window(center_y, center_x, height, width, mm_y, mm_x, field_mm):
    rows = min(height, max(8, round(field_mm / mm_y)))
    cols = min(width, max(8, round(field_mm / mm_x)))
    top = int(np.clip(round(center_y - rows / 2), 0, height - rows))
    left = int(np.clip(round(center_x - cols / 2), 0, width - cols))
    return np.s_[:, top:top + rows, left:left + cols]


def physical_windows(plain, header):
    orientation = nib.orientations.ornt_transform(nib.orientations.io_orientation(header.get_best_affine()), LAS)
    native_y, native_x = (int(np.flatnonzero(orientation[:, 0] == axis)[0]) for axis in (1, 0))
    height, width = plain.shape[-2:]
    mm_y = header.get_zooms()[native_y] * header.get_data_shape()[native_y] / height
    mm_x = header.get_zooms()[native_x] * header.get_data_shape()[native_x] / width
    sampled = plain[::6, ::3, ::3]
    projection = (sampled > -450).mean(axis=0) > 0.25
    rows, cols = np.nonzero(projection)
    cy = 3 * np.median(rows) if len(rows) else height / 2
    cx = 3 * np.median(cols) if len(cols) else width / 2
    bone = gaussian_filter((sampled > 225).mean(axis=0), sigma=1.4)
    yy, xx = np.ogrid[:bone.shape[0], :bone.shape[1]]
    central = ((3 * xx - cx) * mm_x / 35) ** 2
    posterior = (((3 * yy - cy) * mm_y + 45) / 48) ** 2
    anatomical = bone * np.exp(-0.5 * (central + posterior))
    spine_y, spine_x = np.unravel_index(anatomical.argmax(), anatomical.shape)
    if anatomical[spine_y, spine_x] > 0.07:
        local_y, local_x = 3 * spine_y + 45 / mm_y, 3 * spine_x + 12 / mm_x
    else:
        local_y, local_x = cy, cx + 12 / mm_x
    return (crop_window(cy, cx, height, width, mm_y, mm_x, 280),
            crop_window(local_y, local_x, height, width, mm_y, mm_x, 165))


@torch.inference_mode()
def view_grids(plain, synthetic, header):
    result = []
    for window in physical_windows(plain, header):
        ct = torch.tensor(np.ascontiguousarray(plain[window]), dtype=torch.float32, device=DEVICE)
        pair = torch.stack((ct, synthetic[window]))[None]
        volume = F.interpolate(pair, size=VIEW_SHAPE, mode="trilinear", align_corners=False)[0]
        result.append(volume.round().short())
    return torch.stack(result)


def degraded_grid(plain, key):
    centers = np.arange(0, len(plain), 2)
    if centers[-1] != len(plain) - 1:
        centers = np.append(centers, len(plain) - 1)
    rng = np.random.default_rng(SEED + crc32(key.encode("utf-8")))
    coarse = 0.5 * plain[centers].astype(np.float32)
    coarse += 0.25 * plain[np.maximum(centers - 1, 0)]
    coarse += 0.25 * plain[np.minimum(centers + 1, len(plain) - 1)]
    coarse += rng.normal(0, 10, size=coarse.shape).astype(np.float32)
    coarse += float(rng.uniform(-12, 12))
    return np.rint(np.clip(coarse, HU_MIN, HU_MAX)).astype(np.int16), centers


def restore_axial(coarse, indices, depth):
    position = np.arange(depth)
    right = np.searchsorted(indices, position, side="right").clip(1, len(indices) - 1)
    left = right - 1
    weights = (position - indices[left]) / (indices[right] - indices[left])
    fraction = torch.as_tensor(weights, device=coarse.device, dtype=torch.float32)[:, None, None]
    return coarse[left].float().lerp(coarse[right].float(), fraction)


@torch.inference_mode()
def simulate_acquisition(model, compact, key, batch, precision=PRECISION, fmt=FORMAT):
    coarse, indices = degraded_grid(compact, key)
    synthetic = synthesize_grid(model, coarse, precision, fmt, batch)
    restored = restore_axial(torch.as_tensor(coarse, device=DEVICE), indices, len(compact)).round().short()
    return restored.cpu().numpy(), restore_axial(synthetic, indices, len(compact))


def grid_path(run, case):
    return run / "robust_grids" / (case.key + ".npy")


@torch.inference_mode()
def prepare(args, fit, tune, model=None):
    if model is None:
        choose_generator(args.run, args.baseline_v1, tune, args.batch, args.workers)
        model = load_blend(args.run)
    root = args.run / "robust_grids"
    root.mkdir(exist_ok=True)
    signature = {"shape": list(VIEW_SHAPE), "generator_mtime_ns": (args.run / "generator_blend.pt").stat().st_mtime_ns}
    stamp = root / "source.json"
    if stamp.exists() and json.loads(stamp.read_text()) != signature:
        raise ValueError("Cached views were prepared with a different synthesis model")
    write_json(stamp, signature)
    cases = fit + tune
    for i, case in enumerate(cases, 1):
        output = grid_path(args.run, case)
        if not output.exists():
            compact = np.load(pair_cache(args.run, case), mmap_mode="r")[0]
            header = nib.load(case.plain).header
            synthetic = synthesize_grid(model, compact, PRECISION, FORMAT, args.batch)
            clean_views = view_grids(compact, synthetic, header)
            degraded, degraded_cta = simulate_acquisition(model, compact, case.key, args.batch)
            coarse_views = view_grids(degraded, degraded_cta, header)
            packed = torch.stack((clean_views, coarse_views)).cpu().numpy()
            temp = output.with_suffix(".npy.tmp")
            with temp.open("wb") as stream:
                np.save(stream, packed, allow_pickle=False)
            temp.replace(output)
        if i % 20 == 0 or i == len(cases):
            LOGGER.info("Cached both physical views and acquisition variants for %d/%d cases", i, len(cases))


class ViewPairs(Dataset):
    def __init__(self, run, cases, view):
        self.paths = [grid_path(run, case) for case in cases]
        self.labels = [case.label for case in cases]
        self.view = view

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        images = np.load(self.paths[index], mmap_mode="r")[:, self.view].copy()
        return images, np.float32(self.labels[index])


@torch.inference_mode()
def tuning_logits(model, batches):
    model.eval()
    collected, labels = [], []
    for views, target in batches:
        clean, coarse = [classifier_input(views[:, i], channels=3) for i in range(2)]
        with amp(PRECISION):
            predictions = model(torch.cat((clean, coarse))).view(2, -1)
        collected.append(predictions.cpu().numpy())
        labels.extend(target.tolist())
    return np.concatenate(collected, axis=1), np.asarray(labels)


def ranking(logits, labels):
    aucs = [float(roc_auc_score(labels, scores)) for scores in logits]
    nll = float((np.logaddexp(0.0, logits) - logits * labels).mean())
    robust_auc = 0.5 * min(aucs) + 0.5 * np.mean(aucs)
    return {"auc_clean": aucs[0], "auc_degraded": aucs[1], "robust_auc": float(robust_auc), "bce": nll}


def train_view(args, fit, tune, view):
    name = f"classifier_{VIEWS[view]}"
    torch.manual_seed(SEED + view)
    model = CaseClassifier(3, axial_detail=True).to(DEVICE)
    anchor = args.baseline_v2 / "classifier_synthetic_best.pt"
    model.load_state_dict(load_checkpoint(anchor)["model"])
    config = {"epochs": args.epochs, "batch": args.batch, "view": VIEWS[view],
              "patience": args.patience, "min_epochs": args.min_epochs, "seed": SEED + view,
              "precision": PRECISION, "anchor": str(anchor.resolve())}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-4 if view == 0 else 2.5e-4, weight_decay=5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)
    start, history, best, best_epoch = initialize_fit(model, optimizer, scheduler, args.run, name, config)
    if early_stop(args, name, start, best_epoch):
        return
    LOGGER.info("%s config %s, completed epochs %d/%d", name, config, start, args.epochs)
    fit_loader = loader(ViewPairs(args.run, fit, view), args.batch, args.workers, True)
    tune_loader = loader(ViewPairs(args.run, tune, view), args.batch, args.workers, False)
    if not history:
        logits, labels = tuning_logits(model, tune_loader)
        initial = ranking(logits, labels)
        best = [initial["robust_auc"], -initial["bce"]]
        save_checkpoint(args.run / f"{name}_best.pt", {"model": model.state_dict(), "epoch": 0, "config": config})
        LOGGER.info("%s initial tuning AUROC, clean %.3f, degraded %.3f", name, initial["auc_clean"], initial["auc_degraded"])
    torch.cuda.reset_peak_memory_stats(DEVICE)
    for epoch in range(start, args.epochs):
        began = time.monotonic()
        model.train()
        loss_total = torch.zeros((), device=DEVICE)
        for views, target in fit_loader:
            clean, coarse = [augment_volume(classifier_input(views[:, i], channels=3)) for i in range(2)]
            target = target.to(DEVICE, non_blocking=True).mul_(0.96).add_(0.02)
            optimizer.zero_grad(set_to_none=True)
            with amp(PRECISION):
                both = model(torch.cat((clean, coarse))).view(2, -1)
                classification = F.binary_cross_entropy_with_logits(both, target.expand_as(both))
                agreement = (both[0].sigmoid() - both[1].sigmoid()).square().mean()
                loss = classification + 0.30 * agreement
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_total += loss.detach() * len(target)
        raw, labels = tuning_logits(model, tune_loader)
        measured = ranking(raw, labels)
        score = [measured["robust_auc"], -measured["bce"]]
        train_loss = loss_total.item() / len(fit)
        if not np.isfinite([*score, train_loss]).all():
            raise RuntimeError(f"Non-finite training metrics for {name}")
        improved = score > best
        if improved:
            best, best_epoch = score, epoch + 1
        scheduler.step()
        history.append({"epoch": epoch + 1, "train_loss": train_loss, **measured,
                        "seconds": round(time.monotonic() - began, 2),
                        "peak_gpu_gib": torch.cuda.max_memory_allocated(DEVICE) / 1024**3})
        commit_epoch(args.run, name, model, optimizer, scheduler, config, history, best, improved, best_epoch=best_epoch)
        LOGGER.info("%s epoch %d/%d, loss %.4f, clean AUROC %.3f, degraded AUROC %.3f, %.1fs, best %d, max ETA ~%.0fs",
                    name, epoch + 1, args.epochs, train_loss, measured["auc_clean"], measured["auc_degraded"],
                    history[-1]["seconds"], best_epoch, remaining_seconds(history, args.epochs))
        if early_stop(args, name, epoch + 1, best_epoch):
            break


def load_view(run, name):
    model = CaseClassifier(3, axial_detail=True).to(DEVICE).eval()
    model.load_state_dict(load_checkpoint(run / f"classifier_{name}_best.pt")["model"])
    return model


def select_threshold(probabilities, labels):
    values = np.unique(probabilities)
    candidates = np.r_[0.0, 0.5 * (values[1:] + values[:-1]), 1.0]
    predicted = probabilities[None] >= candidates[:, None, None]
    tpr = predicted[:, :, labels == 1].mean(axis=2)
    tnr = (~predicted[:, :, labels == 0]).mean(axis=2)
    balanced = 0.5 * (tpr + tnr)
    feasible = np.flatnonzero(tpr.min(axis=1) >= RECALL_TARGET)
    index = max(feasible, key=lambda i: (balanced[i].min(), balanced[i].mean(), tnr[i].min(), candidates[i]))
    return float(candidates[index]), tpr[index].tolist(), tnr[index].tolist()


def calibrate(args, tune):
    outputs = []
    for i, view in enumerate(VIEWS):
        batches = loader(ViewPairs(args.run, tune, i), args.batch, args.workers, False)
        predictions, labels = tuning_logits(load_view(args.run, view), batches)
        outputs.append(predictions.astype(np.float64))
    # Keep both model views represented in the calibrated ensemble.
    weights = (0.25, 0.5, 0.75)
    candidates = [outputs[0] + weight * (outputs[1] - outputs[0]) for weight in weights]
    summaries = [ranking(candidate, labels) for candidate in candidates]
    choice = max(range(len(weights)), key=lambda i: (summaries[i]["robust_auc"], -abs(weights[i] - 0.5), -summaries[i]["bce"]))
    ensemble = candidates[choice]
    affine = calibrate_logits(ensemble.ravel(), np.tile(labels, 2))
    probabilities = expit(ensemble * affine["scale"] + affine["bias"])
    threshold, tpr, tnr = select_threshold(probabilities, labels)
    result = {"local_fraction": weights[choice], "calibration": affine, "threshold": threshold,
              "development_cases": len(labels), "target_recall": RECALL_TARGET,
              "tune_sensitivity_clean_degraded": tpr, "tune_specificity_clean_degraded": tnr,
              "tune_ranking": summaries[choice], "candidate_local_fractions": list(weights), "candidate_scores": summaries}
    write_json(args.run / "probability_rule.json", result)
    LOGGER.info("Frozen local view fraction %.2f, threshold %.6f, tuning sensitivity %s and specificity %s",
                weights[choice], threshold, tpr, tnr)


@dataclass(frozen=True)
class Pipeline:
    generator: GeneratorBlend
    classifiers: tuple
    rule: dict

    @torch.inference_mode()
    def probability(self, plain, synthetic, header):
        grids = view_grids(plain, synthetic, header)
        logits = []
        for model, grid in zip(self.classifiers, grids):
            with amp(PRECISION):
                logits.append(model(classifier_input(grid[None], channels=3)).item())
        combined = logits[0] + self.rule["local_fraction"] * (logits[1] - logits[0])
        affine = self.rule["calibration"]
        return float(expit(combined * affine["scale"] + affine["bias"]))


def load_pipeline(run):
    rule = json.loads((run / "probability_rule.json").read_text())
    return Pipeline(load_blend(run), tuple(load_view(run, view) for view in VIEWS), rule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "calibrate"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline-v1", type=Path, default=BACKBONE_V1)
    parser.add_argument("--baseline-v2", type=Path, default=BACKBONE_V2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--min-epochs", type=int, default=32)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.batch, args.min_epochs, args.patience) < 1 or args.min_epochs > args.epochs or args.workers < 0:
        parser.error("Use positive epoch counts, patience and batch size")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(
                            args.run / "logs" / f"robust_{args.stage}.log", encoding="utf-8")])
    started = time.monotonic()
    try:
        setup_cuda(SEED, report=LOGGER.info)
        fit, tune, _ = split_cases(args.run)
        if args.stage == "prepare":
            prepare(args, fit, tune)
        elif args.stage == "calibrate":
            calibrate(args, tune)
        else:
            for i in range(len(VIEWS)):
                train_view(args, fit, tune, i)
            calibrate(args, tune)
    except Exception:
        LOGGER.exception("%s failed", args.stage)
        raise SystemExit(1) from None
    LOGGER.info("Finished %s in %.1fs", args.stage, time.monotonic() - started)
