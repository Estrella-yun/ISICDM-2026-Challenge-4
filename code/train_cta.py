"""Train CTA synthesis and case-level dissection models on the development split."""

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from cta_data import HU_MAX, HU_MIN, HU_SCALE, SEED, pair_cache, split_cases, write_json
from cta_models import CLASS_SHAPE, DETAIL_CLASS_SHAPE, CaseClassifier, SliceGenerator, slice_context


DEVICE = torch.device("cuda:0")
LOGGER = logging.getLogger(__name__)


def setup_cuda(seed, report=None, *, device=DEVICE):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA-compatible GPU")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision("high")
    gpu = torch.cuda.get_device_properties(device)
    fraction = min(1.0, 80 * 1024**3 / gpu.total_memory)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    device_info = f"Accelerator: {gpu.name}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}"
    if report is None:
        print(device_info, flush=True)
    else:
        report(device_info)


def amp(precision):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16")


def save_checkpoint(path, payload):
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def write_history(run, name, history):
    write_json(run / (name + "_history.json"), history)


def remaining_seconds(history, epochs):
    recent_epochs = history[1:][-5:] or history
    seconds_per_epoch = np.median([epoch["seconds"] for epoch in recent_epochs])
    return float(seconds_per_epoch * (epochs - len(history)))


def training_config(args, **parameters):
    config = {"epochs": args.epochs, "batch": args.batch, "precision": args.precision,
              "channels_last": args.channels_last, "seed": args.seed, **parameters}
    if args.recipe != "v1" or args.patience:
        config.update(recipe=args.recipe, patience=args.patience, min_epochs=args.min_epochs)
    return config


def early_stop(args, name, epoch, best_epoch):
    if args.patience and epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
        LOGGER.info("Early stopped %s at epoch %d, selected epoch %d", name, epoch, best_epoch)
        return True
    return False


class PairedSlices(Dataset):
    def __init__(self, run, cases, samples, training, acquisition="native"):
        self.data = [np.load(pair_cache(run, case), mmap_mode="r") for case in cases]
        self.samples = samples
        self.training = training
        self.acquisition = acquisition

    def __len__(self):
        return len(self.data) * self.samples

    def __getitem__(self, index):
        case_index, slot = divmod(index, self.samples)
        grid = self.data[case_index]
        depth = grid.shape[1]
        low, high = slot * depth // self.samples, (slot + 1) * depth // self.samples
        high = max(low + 1, high)
        center = np.random.randint(low, high) if self.training else (low + high - 1) // 2
        coarse = self.acquisition == "coarse" or (self.acquisition == "mixed" and np.random.random() < 0.4)
        spacing = 2 if coarse else 1
        adjacent = (center + np.arange(-2, 3) * spacing).clip(0, depth - 1)
        image = grid[0, adjacent]
        if coarse:
            filtered = 2 * image.astype(np.int32)
            filtered += grid[0, np.maximum(adjacent - 1, 0)]
            filtered += grid[0, np.minimum(adjacent + 1, depth - 1)]
            image = ((filtered + 2) // 4).astype(np.int16)
        return image, grid[1, center:center + 1].copy()


def loader(dataset, batch, workers, shuffle):
    return DataLoader(
        dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )


def synthesis_loss(predicted, target, plain):
    soft = (plain > -0.4) & (plain < 0.6)
    enhanced = soft & (target > 0.18) & (target - plain > 0.07)
    difference = predicted - target
    reconstruction = (difference.abs() * (1.0 + 0.6 * soft + 1.6 * enhanced)).mean()
    horizontal = (difference[..., 1:] - difference[..., :-1]).abs().mean()
    vertical = (difference[..., 1:, :] - difference[..., :-1, :]).abs().mean()
    return reconstruction + 0.075 * (horizontal + vertical)


def augment_slices(image, target):
    batch = len(image)
    angle = (torch.rand(batch, device=DEVICE) - 0.5) * 0.16
    scale = 0.96 + 0.08 * torch.rand(batch, device=DEVICE)
    cosine, sine = angle.cos() * scale, angle.sin() * scale
    rotation = torch.stack((cosine, -sine, sine, cosine), dim=1).reshape(batch, 2, 2)
    offset = 0.10 * torch.rand((batch, 2, 1), device=DEVICE) - 0.05
    pair = torch.cat((image, target), dim=1)
    grid = F.affine_grid(torch.cat((rotation, offset), dim=2), pair.shape, align_corners=False)
    transformed = F.grid_sample(pair, grid, padding_mode="border", align_corners=False)
    plain, contrast = transformed[:, :5], transformed[:, 5:]
    jitter = 0.04 * torch.rand((batch, 1, 1, 1), device=DEVICE) - 0.02
    return (plain + jitter).clamp_(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE), contrast


def robust_synthesis_loss(predicted, target, plain):
    soft = (plain > -0.4) & (plain < 0.6)
    enhanced = soft & (target > 0.18) & (target - plain > 0.07)
    difference = predicted - target
    reconstruction = (difference.abs() * (1.0 + 0.5 * soft + 1.25 * enhanced)).mean()
    coarse = F.avg_pool2d(difference, kernel_size=4).abs().mean()
    residual = predicted - plain
    smooth = (residual[..., 1:] - residual[..., :-1]).abs().mean()
    smooth += (residual[..., 1:, :] - residual[..., :-1, :]).abs().mean()
    return reconstruction + 0.18 * coarse + 0.045 * smooth


def local_ssim(predicted, target, data_range, window=5):
    """Average local SSIM on a single-channel 2D image batch."""
    moments = F.avg_pool2d(torch.cat((predicted, target, predicted.square(), target.square(),
                                     predicted * target), dim=1), window, stride=2)
    left, right, left_sq, right_sq, cross = moments.split(1, dim=1)
    numerator = (2 * left * right + (0.01 * data_range) ** 2)
    numerator = numerator * (2 * (cross - left * right) + (0.03 * data_range) ** 2)
    denominator = (left.square() + right.square() + (0.01 * data_range) ** 2)
    variance = (left_sq - left.square()).clamp_min(0) + (right_sq - right.square()).clamp_min(0)
    return (numerator / (denominator * (variance + (0.03 * data_range) ** 2))).mean()


def detail_synthesis_loss(predicted, target, plain):
    predicted = predicted.float()
    error = predicted - target
    tissue = (target > -0.35) & (target < 1.2)
    contrast = tissue & (target - plain > 0.08)
    mae = (error.abs() * (1.0 + 0.45 * tissue + 0.65 * contrast)).mean()
    edges_x = error.diff(dim=-1).abs() * (1 + 2 * (tissue[..., 1:] & tissue[..., :-1]))
    edges_y = error.diff(dim=-2).abs() * (1 + 2 * (tissue[..., 1:, :] & tissue[..., :-1, :]))
    soft_prediction = (predicted.clamp(-0.24, 0.8) + 0.24) / 1.04
    soft_target = (target.clamp(-0.24, 0.8) + 0.24) / 1.04
    structure = sum(1 - local_ssim(F.avg_pool2d(soft_prediction, scale),
                                  F.avg_pool2d(soft_target, scale), 1.0) for scale in (2, 4)) / 2
    return mae + 0.055 * (edges_x.mean() + edges_y.mean()) + 0.14 * structure


def augment_reconstruction(image):
    shape = (len(image), 1, 1, 1)
    strength = torch.rand(shape, device=image.device) * 0.55 - 0.14
    smooth = F.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
    noise = torch.rand(shape, device=image.device) * 0.035 * torch.randn_like(image)
    return (image + strength * (smooth - image) + noise).clamp_(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE)


@torch.inference_mode()
def tune_generator(model, batches, precision, fmt, include_structure=False):
    model.eval()
    sums = torch.zeros(5, device=DEVICE, dtype=torch.float64)
    ssim_total = torch.zeros((), device=DEVICE)
    for image, target in batches:
        image = image.to(DEVICE, non_blocking=True).float().div_(HU_SCALE).contiguous(memory_format=fmt)
        target = target.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
        with amp(precision):
            prediction = model(image).clamp(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE)
        plain = image[:, 2:3]
        error = (prediction - target).abs()
        soft = (plain > -0.4) & (plain < 0.6)
        sums += torch.stack((error.sum(), (error * soft).sum(), soft.sum(),
                             (plain - target).abs().sum(), error.new_tensor(error.numel())))
        if include_structure:
            source = F.avg_pool2d((prediction.float() - HU_MIN / HU_SCALE), 2)
            reference = F.avg_pool2d((target - HU_MIN / HU_SCALE), 2)
            ssim_total += len(image) * local_ssim(source, reference, (HU_MAX - HU_MIN) / HU_SCALE)
    total, soft_total, soft_pixels, baseline, count = sums.tolist()
    metrics = {
        "mae_hu": HU_SCALE * total / count,
        "soft_tissue_mae_hu": HU_SCALE * soft_total / max(soft_pixels, 1),
        "identity_mae_hu": HU_SCALE * baseline / count,
    }
    if include_structure:
        metrics["compact_ssim"] = ssim_total.item() / len(batches.dataset)
    return metrics


def generator_tune_score(result, include_structure):
    score = 0.7 * result["mae_hu"] + 0.3 * result["soft_tissue_mae_hu"]
    if include_structure:
        score += 65 * (1 - result["compact_ssim"])
    return score


def initialize_fit(model, optimizer, scheduler, run, name, config):
    path = run / (name + "_last.pt")
    if not path.exists():
        return 0, [], None, 0
    state = load_checkpoint(path)
    if state["config"] != config:
        raise ValueError(f"Training configuration differs from {path.name}")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    best_epoch = state.get("best_epoch")
    if best_epoch is None:
        best_epoch = load_checkpoint(run / (name + "_best.pt"))["epoch"]
    return state["epoch"], state["history"], state["best_score"], best_epoch


def commit_epoch(run, name, model, optimizer, scheduler, config, history, best_score, improved, **extra):
    state = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "config": config,
        "epoch": len(history), "history": history, "best_score": best_score, **extra,
    }
    if improved:
        save_checkpoint(run / (name + "_best.pt"), state)
    save_checkpoint(run / (name + "_last.pt"), state)
    write_history(run, name, history)


def train_generator(args, fit, tune):
    fmt = torch.channels_last if args.channels_last else torch.contiguous_format
    improved_recipe = args.recipe != "v1"
    structure = args.recipe == "v4"
    robust_acquisition = args.recipe in ("v3", "v4")
    config = training_config(args, slices_per_case=args.slices)
    model = SliceGenerator().to(device=DEVICE, memory_format=fmt)
    if args.generator_init:
        config["initial_generator"] = str(args.generator_init.resolve())
        model.load_state_dict(load_checkpoint(args.generator_init)["model"])
    learning_rate = 9e-5 if args.generator_init else (4e-4 if improved_recipe else 3e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=3e-4 if improved_recipe else 1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                          eta_min=1e-5 if args.generator_init else 3e-5)
    start, history, best, best_epoch = initialize_fit(model, optimizer, scheduler, args.run, "generator", config)
    LOGGER.info("Generator configuration %s, completed epochs %d/%d", config, start, args.epochs)
    if early_stop(args, "generator", start, best_epoch):
        return
    acquisition = "mixed" if robust_acquisition else "native"
    training = loader(PairedSlices(args.run, fit, args.slices, True, acquisition), args.batch, args.workers, True)
    tuning = loader(PairedSlices(args.run, tune, 24 if improved_recipe else 16, False), args.batch, args.workers, False)
    if robust_acquisition:
        coarse_tuning = loader(PairedSlices(args.run, tune, 24, False, "coarse"), args.batch, args.workers, False)
    loss_fn = detail_synthesis_loss if structure else robust_synthesis_loss if improved_recipe else synthesis_loss
    torch.cuda.reset_peak_memory_stats(DEVICE)
    for epoch in range(start, args.epochs):
        began = time.monotonic()
        model.train()
        loss_sum = torch.zeros((), device=DEVICE)
        for step, (image, target) in enumerate(training, 1):
            image = image.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
            target = target.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
            if improved_recipe:
                image, target = augment_slices(image, target)
            if structure:
                image = augment_reconstruction(image)
            image = image.contiguous(memory_format=fmt)
            optimizer.zero_grad(set_to_none=True)
            with amp(args.precision):
                prediction = model(image)
                loss = loss_fn(prediction, target, image[:, 2:3])
                if args.recipe == "v3":
                    loss = 0.6 * loss + 0.4 * synthesis_loss(prediction, target, image[:, 2:3])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += loss.detach()
            if step % 50 == 0:
                LOGGER.info("Generator %d/%d batch %d/%d loss %.4f",
                            epoch + 1, args.epochs, step, len(training), loss.item())
        result = tune_generator(model, tuning, args.precision, fmt, structure)
        score = generator_tune_score(result, structure)
        if robust_acquisition:
            coarse = tune_generator(model, coarse_tuning, args.precision, fmt, structure)
            result["coarse_mae_hu"] = coarse["mae_hu"]
            result["coarse_soft_tissue_mae_hu"] = coarse["soft_tissue_mae_hu"]
            if structure:
                result["coarse_compact_ssim"] = coarse["compact_ssim"]
            score = 0.55 * score + 0.45 * generator_tune_score(coarse, structure)
        train_loss = loss_sum.item() / len(training)
        if not np.isfinite(score) or not np.isfinite(train_loss):
            raise RuntimeError("Non-finite generator training metrics")
        improved = best is None or score < best
        if improved:
            best = score
            best_epoch = epoch + 1
        scheduler.step()
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "tune_score": score,
                        **result, "peak_gpu_gib": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,
                        "seconds": round(time.monotonic() - began, 2)})
        commit_epoch(args.run, "generator", model, optimizer, scheduler, config, history, best, improved,
                     best_epoch=best_epoch)
        LOGGER.info("Generator epoch %d/%d: loss %.4f, tune MAE %.2f HU (plain %.2f), %.1fs, best %d, max ETA ~%.0fs",
                    epoch + 1, args.epochs, train_loss, result["mae_hu"], result["identity_mae_hu"],
                    history[-1]["seconds"], best_epoch, remaining_seconds(history, args.epochs))
        if robust_acquisition:
            LOGGER.info("Acquisition tuning MAE %.2f HU, clean/coarse selection score %.2f",
                        result["coarse_mae_hu"], score)
        if early_stop(args, "generator", epoch + 1, best_epoch):
            break


def load_generator(run):
    return load_generator_weight(run / "generator_best.pt")


def load_generator_weight(path, *, device=DEVICE):
    state = load_checkpoint(path)
    fmt = torch.channels_last if state["config"]["channels_last"] else torch.contiguous_format
    model = SliceGenerator().to(device=device, memory_format=fmt)
    model.load_state_dict(state["model"])
    return model.eval(), state["config"]["precision"], fmt


@torch.inference_mode()
def synthesize_grid(model, plain, precision, fmt, batch, *, device=DEVICE):
    image = torch.tensor(np.asarray(plain), device=device, dtype=torch.float32).div_(HU_SCALE)
    outputs = []
    for centers in torch.arange(len(image), device=device).split(batch):
        neighbors = image[slice_context(centers, len(image))].contiguous(memory_format=fmt)
        with amp(precision):
            predicted = model(neighbors)[:, 0]
        outputs.append((predicted * HU_SCALE).clamp_(HU_MIN, HU_MAX))
    return torch.cat(outputs)


@torch.inference_mode()
def classification_grid(plain, synthesized, recipe="v1"):
    # Position the in-plane crop using only the noncontrast image.
    projection = (plain[::6, ::4, ::4] > -450).mean(axis=0) > 0.25
    rows, cols = np.nonzero(projection)
    height, width = plain.shape[-2:]
    side = (2 * min(height, width) // 3) if recipe == "v2" else (3 * min(height, width) // 4)
    cy = round(4 * np.median(rows)) if len(rows) else height // 2
    cx = round(4 * np.median(cols)) if len(cols) else width // 2
    top = min(max(cy - side // 2, 0), height - side)
    left = min(max(cx - side // 2, 0), width - side)
    window = np.s_[:, top:top + side, left:left + side]
    ct = torch.tensor(np.asarray(plain[window]), device=DEVICE, dtype=torch.float32)
    pair = torch.stack((ct, synthesized[window]))[None]
    shape = DETAIL_CLASS_SHAPE if recipe == "v2" else CLASS_SHAPE
    return F.interpolate(pair, size=shape, mode="trilinear", align_corners=False)[0].round().short()


def classifier_cache_path(run, case):
    return run / "classifier_grids" / (case.key + ".npy")


def classifier_cache_signature(run, recipe):
    checkpoint = (run / "generator_best.pt").stat()
    signature = {"generator_size": checkpoint.st_size, "generator_mtime": checkpoint.st_mtime_ns,
                 "shape": list(DETAIL_CLASS_SHAPE if recipe == "v2" else CLASS_SHAPE)}
    if recipe == "v2":
        signature["recipe"] = recipe
    return signature


def build_classifier_cache(args, cases):
    signature = classifier_cache_signature(args.run, args.recipe)
    root = args.run / "classifier_grids"
    root.mkdir(exist_ok=True)
    stamp = root / "source.json"
    if stamp.exists() and json.loads(stamp.read_text()) != signature:
        raise ValueError("Classifier cache was made with a different generator or grid")
    write_json(stamp, signature)
    model, precision, fmt = load_generator(args.run)
    for i, case in enumerate(cases, 1):
        output = classifier_cache_path(args.run, case)
        if not output.exists():
            plain = np.load(pair_cache(args.run, case), mmap_mode="r")[0]
            synthesized = synthesize_grid(model, plain, precision, fmt, args.batch)
            grid = classification_grid(plain, synthesized, args.recipe).cpu().numpy()
            temp = output.with_suffix(".npy.tmp")
            with temp.open("wb") as stream:
                np.save(stream, grid, allow_pickle=False)
            temp.replace(output)
        if i % 20 == 0 or i == len(cases):
            LOGGER.info("Synthesized development CTA and classifier input for %d/%d cases", i, len(cases))


class CaseVolumes(Dataset):
    def __init__(self, run, cases, channels, repeats=1):
        self.paths = [classifier_cache_path(run, case) for case in cases]
        self.labels = [case.label for case in cases]
        self.channels = min(channels, 2)
        self.repeats = repeats

    def __len__(self):
        return self.repeats * len(self.labels)

    def __getitem__(self, index):
        index %= len(self.labels)
        volume = np.load(self.paths[index], mmap_mode="r")[:self.channels].copy()
        return volume, np.float32(self.labels[index])


def classifier_input(image, channels=None):
    hu = image.to(DEVICE, non_blocking=True).float()
    if channels == 3:
        difference = (hu[:, 1:2] - hu[:, :1]).clamp_(-180, 180).div_(180)
        return torch.cat((hu.clamp_(-160, 400).sub_(120).div_(280), difference), dim=1)
    return hu.clamp_(-160, 400).sub_(120).div_(280)


def augment_volume(image):
    batch = len(image)
    shape = (batch, 1, 1, 1, 1)
    gain = torch.rand(shape, device=DEVICE) * 0.16 + 0.92
    bias = torch.rand(shape, device=DEVICE) * 0.12 - 0.06
    affine = torch.eye(3, 4, device=DEVICE).expand(batch, -1, -1).clone()
    angles = (torch.rand(batch, device=DEVICE) - 0.5) * 0.22
    scale = torch.rand(batch, device=DEVICE) * 0.14 + 0.93
    affine[:, 0, 0] = affine[:, 1, 1] = angles.cos() * scale
    affine[:, 0, 1] = -angles.sin() * scale
    affine[:, 1, 0] = angles.sin() * scale
    affine[:, 2, 2] = scale
    affine[:, :, 3] = torch.rand((batch, 3), device=DEVICE) * 0.12 - 0.06
    grid = F.affine_grid(affine, image.size(), align_corners=False)
    shifted = F.grid_sample(image, grid, padding_mode="border", align_corners=False)
    shifted.mul_(gain)
    shifted[:, :2].add_(bias)
    return shifted.clamp_(-1, 1)


def mix_cases(image, target):
    fraction = float(np.random.beta(0.3, 0.3))
    order = torch.randperm(len(image), device=DEVICE)
    image = image.lerp(image[order], fraction)
    target = target.lerp(target[order], fraction).mul_(0.96).add_(0.02)
    return image, target


def calibrate_logits(logits, labels):
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)

    def objective(parameters):
        scale, bias = parameters
        changed = logits * scale + bias
        nll = (np.logaddexp(0.0, changed) - labels * changed).mean()
        return nll + 0.015 * ((scale - 1.0) ** 2 + bias ** 2)

    result = minimize(objective, (1.0, 0.0), method="L-BFGS-B", bounds=((0.1, 4.0), (-3.0, 3.0)))
    if not result.success:
        raise RuntimeError(f"Probability calibration did not converge: {result.message}")
    return dict(zip(("scale", "bias"), map(float, result.x)))


@torch.inference_mode()
def classifier_tuning(model, tuning, precision, fmt, channels, target_sensitivity):
    model.eval()
    actual, raw_logits, scores, losses = [], [], [], []
    for volume, target in tuning:
        image = classifier_input(volume, channels).contiguous(memory_format=fmt)
        with amp(precision):
            logits = model(image)
        raw_logits.extend(logits.cpu().tolist())
        scores.extend(logits.sigmoid().cpu().tolist())
        actual.extend(target.tolist())
        losses.append(F.binary_cross_entropy_with_logits(logits, target.to(DEVICE), reduction="sum").item())
    scores = np.asarray(scores)
    calibration = {"scale": 1.0, "bias": 0.0}
    if target_sensitivity is not None:
        raw_logits = np.asarray(raw_logits)
        calibration = calibrate_logits(raw_logits, np.asarray(actual))
        scores = expit(raw_logits * calibration["scale"] + calibration["bias"])
    fpr, tpr, thresholds = roc_curve(actual, scores, drop_intermediate=False)
    valid = (thresholds >= 0) & (thresholds <= 1)
    if target_sensitivity is None:
        options = np.flatnonzero(valid & (tpr - fpr >= (tpr - fpr)[valid].max() - 1e-12))
    else:
        feasible = valid & (tpr >= target_sensitivity)
        most_specific = feasible & (fpr <= fpr[feasible].min() + 1e-12)
        options = np.flatnonzero(most_specific & (tpr >= tpr[most_specific].max() - 1e-12))
    index = options[np.argmin(np.abs(thresholds[options] - 0.5))]
    return {"auroc": float(roc_auc_score(actual, scores)), "bce": sum(losses) / len(actual),
            "threshold": float(thresholds[index]), "calibration": calibration,
            "tune_sensitivity": float(tpr[index]), "tune_specificity": float(1 - fpr[index])}


def train_classifier(args, fit, tune, channels):
    name = "classifier_synthetic" if channels > 1 else "classifier_plain"
    improved_recipe = args.recipe == "v2"
    fmt = torch.channels_last_3d if args.channels_last else torch.contiguous_format
    torch.manual_seed(args.seed)
    repeat_count = 2 if improved_recipe else 1
    target_sensitivity = 0.85 if improved_recipe else None
    config = training_config(args, channels=channels)
    if improved_recipe:
        config.update(repeats=repeat_count, tpr_target=target_sensitivity)
    model = CaseClassifier(channels, axial_detail=improved_recipe).to(device=DEVICE, memory_format=fmt)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4 if improved_recipe else 5e-4,
                                  weight_decay=5e-3 if improved_recipe else 2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-5)
    start, history, best, best_epoch = initialize_fit(model, optimizer, scheduler, args.run, name, config)
    LOGGER.info("%s configuration %s, completed epochs %d/%d", name, config, start, args.epochs)
    if early_stop(args, name, start, best_epoch):
        return
    training = loader(CaseVolumes(args.run, fit, channels, repeats=repeat_count), args.batch, args.workers, True)
    tuning = loader(CaseVolumes(args.run, tune, channels), args.batch, args.workers, False)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    for epoch in range(start, args.epochs):
        began = time.monotonic()
        model.train()
        loss_sum = torch.zeros((), device=DEVICE)
        for volume, target in training:
            image = augment_volume(classifier_input(volume, channels))
            target = target.to(DEVICE, non_blocking=True)
            if improved_recipe:
                image, target = mix_cases(image, target)
            image = image.contiguous(memory_format=fmt)
            optimizer.zero_grad(set_to_none=True)
            with amp(args.precision):
                loss = F.binary_cross_entropy_with_logits(model(image), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += loss.detach() * len(volume)
        metrics = classifier_tuning(model, tuning, args.precision, fmt, channels, target_sensitivity)
        score = [metrics["auroc"], -metrics["bce"]]
        train_loss = loss_sum.item() / len(training.dataset)
        if not np.isfinite(score).all() or not np.isfinite(train_loss):
            raise RuntimeError(f"Non-finite {name} training metrics")
        improved = best is None or score > best
        if improved:
            best = score
            best_epoch = epoch + 1
        scheduler.step()
        history.append({"epoch": epoch + 1, "train_loss": train_loss, **metrics,
                        "peak_gpu_gib": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,
                        "seconds": round(time.monotonic() - began, 2)})
        commit_epoch(args.run, name, model, optimizer, scheduler, config, history, best, improved,
                     threshold=metrics["threshold"], calibration=metrics["calibration"], best_epoch=best_epoch)
        LOGGER.info("%s epoch %d/%d: loss %.4f, tune AUROC %.3f, %.1fs, best %d, max ETA ~%.0fs",
                    name, epoch + 1, args.epochs, train_loss, metrics["auroc"],
                    history[-1]["seconds"], best_epoch, remaining_seconds(history, args.epochs))
        if early_stop(args, name, epoch + 1, best_epoch):
            break


@dataclass(frozen=True)
class Classifier:
    model: CaseClassifier
    precision: str
    memory_format: torch.memory_format
    channels: int
    recipe: str
    threshold: float
    scale: float
    bias: float


def load_classifier(run, name):
    state = load_checkpoint(run / (name + "_best.pt"))
    config = state["config"]
    fmt = torch.channels_last_3d if config["channels_last"] else torch.contiguous_format
    recipe = config.get("recipe", "v1")
    model = CaseClassifier(config["channels"], axial_detail=recipe == "v2").to(device=DEVICE, memory_format=fmt)
    model.load_state_dict(state["model"])
    calibration = state.get("calibration", {"scale": 1.0, "bias": 0.0})
    return Classifier(model.eval(), config["precision"], fmt, config["channels"], recipe,
                      state["threshold"], calibration["scale"], calibration["bias"])


@torch.inference_mode()
def case_probability(loaded, volume):
    image = classifier_input(volume[None, :min(loaded.channels, 2)], loaded.channels)
    with amp(loaded.precision):
        logit = loaded.model(image.contiguous(memory_format=loaded.memory_format)).item()
    return float(expit(logit * loaded.scale + loaded.bias))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generator", "classifier-cache", "classifiers"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--slices", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--recipe", choices=("v1", "v2", "v3", "v4"), default="v1")
    parser.add_argument("--generator-init", type=Path)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--min-epochs", type=int, default=1)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.slices, args.min_epochs) < 1 or min(args.workers, args.patience) < 0:
        parser.error("Epochs, batch and slices must be positive, and workers and patience must be nonnegative")
    if args.min_epochs > args.epochs:
        parser.error("Minimum epochs must not exceed the epoch limit")
    if args.stage != "generator" and (args.recipe in ("v3", "v4") or args.generator_init):
        parser.error("Use the corresponding experiment script for classifier preparation and training")
    log_dir = args.run / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_dir / f"{args.stage}.log", encoding="utf-8")],
    )
    began = time.monotonic()
    LOGGER.info("Starting %s", args.stage)
    try:
        setup_cuda(args.seed, report=LOGGER.info)
        fit, tune, _ = split_cases(args.run)
        if args.stage == "generator":
            train_generator(args, fit, tune)
        elif args.stage == "classifier-cache":
            build_classifier_cache(args, fit + tune)
        else:
            signature = args.run / "classifier_grids" / "source.json"
            if json.loads(signature.read_text()) != classifier_cache_signature(args.run, args.recipe):
                raise ValueError("Classifier cache was made with a different generator or grid")
            train_classifier(args, fit, tune, channels=3 if args.recipe == "v2" else 2)
            train_classifier(args, fit, tune, channels=1)
    except Exception:
        LOGGER.exception("Stage %s failed after %.1fs", args.stage, time.monotonic() - began)
        raise SystemExit(1) from None
    LOGGER.info("Finished %s in %.1fs", args.stage, time.monotonic() - began)
