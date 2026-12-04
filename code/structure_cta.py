"""Train paired structural synthesis and acquisition-aware case ranking for V4."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
from openpyxl import load_workbook
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch import nn
from torch.nn import functional as F

from cta_data import DATA_ROOT, HU_MAX, HU_MIN, HU_SCALE, SEED, pair_cache, source_signature, split_cases, write_json
from cta_models import CaseClassifier
from robust_cta import (
    FORMAT, PRECISION, GeneratorBlend, ViewPairs, degraded_grid, generator_model,
    load_pipeline as load_v3, physical_windows, prepare, restore_axial, simulate_acquisition, view_grids,
)
from train_cta import (
    DEVICE, PairedSlices, amp, augment_volume, calibrate_logits, classifier_input,
    commit_epoch, generator_tune_score, initialize_fit, load_checkpoint, loader, local_ssim,
    remaining_seconds, save_checkpoint, setup_cuda, synthesize_grid,
)
from validate_cta import ImageMetrics, classification_metrics, load_pair, reconstruct_native, write_csv
from validate_robust_cta import average_fields, predict

LOGGER = logging.getLogger(__name__)
V3 = Path("/root/bs/runs/cta_robust_v3")
GENERATOR_MIXES = (0.0, 0.25, 0.5, 0.75, 1.0)
RECALL_TARGET = 0.90


def v3_generator(state, *, device=DEVICE):
    fraction = state["v3_fraction"]
    anchor = generator_model(state["anchor"], device=device) if fraction < 1 else None
    adapted = generator_model(state["adapted"], device=device) if fraction > 0 else None
    return GeneratorBlend(anchor, adapted, fraction).eval()


def load_generator(run):
    return load_generator_weight(run / "generator_blend.pt")


def load_generator_weight(path, *, device=DEVICE):
    state = load_checkpoint(path)
    fraction = state["fraction"]
    anchor = v3_generator(state["previous"], device=device) if fraction < 1 else None
    adapted = generator_model(state["adapted"], device=device) if fraction > 0 else None
    return GeneratorBlend(anchor, adapted, fraction).eval().requires_grad_(False)


@torch.inference_mode()
def choose_generator(args, tune):
    destination = args.run / "generator_blend.pt"
    if destination.is_file():
        return
    previous = load_checkpoint(args.prior / "generator_blend.pt")
    adapted = load_checkpoint(args.run / "generator_best.pt")["model"]
    anchor, candidate = v3_generator(previous), generator_model(adapted)
    acquired = {}
    for condition in ("native", "coarse"):
        batches = loader(PairedSlices(args.run, tune, 24, False, condition), args.batch, args.workers, False)
        sums = torch.zeros((len(GENERATOR_MIXES), 3), device=DEVICE, dtype=torch.float64)
        pixels = tissue_pixels = 0
        for images, targets in batches:
            image = images.to(DEVICE, non_blocking=True).float() / HU_SCALE
            target = targets.to(DEVICE, non_blocking=True).float() / HU_SCALE
            with amp(PRECISION):
                original, updated = anchor(image), candidate(image)
            tissue = (image[:, 2:3] > -0.4) & (image[:, 2:3] < 0.6)
            reference = F.avg_pool2d(target - HU_MIN / HU_SCALE, 2)
            for i, weight in enumerate(GENERATOR_MIXES):
                prediction = original.lerp(updated, weight).clamp(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE)
                error = (prediction - target).abs()
                signal = F.avg_pool2d(prediction - HU_MIN / HU_SCALE, 2)
                ssim = local_ssim(signal, reference, (HU_MAX - HU_MIN) / HU_SCALE)
                sums[i] += torch.stack((error.sum(), (error * tissue).sum(), ssim * len(image)))
            pixels += target.numel()
            tissue_pixels += int(tissue.sum())
        acquired[condition] = [
            {"mae_hu": float(mae * HU_SCALE / pixels), "soft_tissue_mae_hu": float(soft * HU_SCALE / tissue_pixels),
             "compact_ssim": float(ssim / len(batches.dataset))}
            for mae, soft, ssim in sums.tolist()
        ]
    scores = [0.55 * generator_tune_score(native, True) + 0.45 * generator_tune_score(coarse, True)
              for native, coarse in zip(acquired["native"], acquired["coarse"])]
    selected = int(np.argmin(scores))
    fraction = GENERATOR_MIXES[selected]
    write_json(args.run / "generator_selection.json", {
        "v4_fraction": fraction, "candidates": list(GENERATOR_MIXES), "scores": scores, "metrics": acquired,
    })
    save_checkpoint(destination, {"previous": previous, "adapted": adapted, "fraction": fraction})
    LOGGER.info("Frozen synthesis fraction %.2f, acquisition-weighted structural score %.4f (V3 %.4f)",
                fraction, scores[selected], scores[0])


def development_vendors(cases):
    keys = {case.key for case in cases}
    workbook = load_workbook(DATA_ROOT / "主动脉配准数据400例_标签.xlsx", read_only=True, data_only=True)
    try:
        rows = iter(workbook["病例标签"].values)
        fields = next(rows)
        key_field, vendor_field = fields.index("病例ID"), fields.index("设备")
        raw = {row[key_field]: str(row[vendor_field]) for row in rows if row[key_field] in keys}
    finally:
        workbook.close()
    if raw.keys() != keys:
        raise ValueError("Missing development scanner metadata")
    labels = {name: index for index, name in enumerate(sorted(set(raw.values())))}
    return {key: labels[name] for key, name in raw.items()}


class BothViews(ViewPairs):
    def __init__(self, run, cases, vendors, weights):
        super().__init__(run, cases, 0)
        self.vendors = [vendors[case.key] for case in cases]
        self.weights = [weights.get((vendor, case.label), 1.0) for vendor, case in zip(self.vendors, cases)]

    def __getitem__(self, index):
        volumes = np.load(self.paths[index], allow_pickle=False)
        return volumes, np.float32(self.labels[index]), self.vendors[index], np.float32(self.weights[index])


class SpatialClassifier(CaseClassifier):
    """Combine both physical windows and classify from learned axial interval scores."""

    def __init__(self):
        super().__init__(3, axial_detail=True)
        self.interval = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.interval[-1].weight)
        nn.init.zeros_(self.interval[-1].bias)

    def forward(self, x):
        features = self.encoder(x).float()
        tokens = torch.cat((features.mean(dim=(-2, -1)), features.amax(dim=(-2, -1))), dim=1).transpose(1, 2)
        weights = self.attention(tokens).float().softmax(dim=1)
        pooled = torch.cat(((weights * tokens).sum(dim=1), tokens.mean(dim=1)), dim=1)
        context = self.head(pooled).float().view(-1, 2)
        intervals = self.interval(tokens).float().squeeze(-1)
        spatial = 0.65 * (torch.logsumexp(intervals / 0.65, dim=1) - np.log(intervals.shape[1]))
        # Views are consecutive per patient, with the narrow field second.
        return 0.60 * context[:, 0] + 0.40 * context[:, 1] + 0.35 * spatial.view(-1, 2)[:, 1]


def scanner_augmented(input):
    shape = (len(input), 1, 1, 1, 1)
    bands = torch.rand(shape, device=DEVICE) * 0.45 - 0.12
    low_pass = F.avg_pool3d(input, (1, 3, 3), stride=1, padding=(0, 1, 1), count_include_pad=False)
    changed = input + bands * (low_pass - input)
    intensity = torch.rand(shape, device=DEVICE) * 0.06 - 0.03
    noise_scale = torch.rand(shape, device=DEVICE) * 0.038
    noise = torch.randn_like(input[:, :1]) * noise_scale
    changed[:, :2].add_(intensity + noise)
    return augment_volume(changed)


def hard_pair_loss(logits, labels, vendor):
    positive, negative = labels == 1, labels == 0
    if not positive.any() or not negative.any():
        return logits.new_zeros(())
    worst_positive, worst_negative = logits[:, positive], logits[:, negative]
    with torch.no_grad():
        pos_focus = 0.3 + torch.sigmoid((worst_positive.median(dim=1, keepdim=True).values - worst_positive) / 0.8)
        neg_focus = 0.3 + torch.sigmoid((worst_negative - worst_negative.median(dim=1, keepdim=True).values) / 0.8)
        same_vendor = vendor[positive, None] == vendor[None, negative]
        weights = pos_focus[:, :, None] * neg_focus[:, None, :] * (0.4 + 0.6 * same_vendor)
    violations = F.softplus(0.3 + worst_negative[:, None, :] - worst_positive[:, :, None])
    return (violations * weights).sum() / weights.sum()


def specificity_at_recall(labels, scores, recall):
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return float(1 - fpr[tpr >= recall].min())


def acquisition_score(logits, labels, vendors):
    results = []
    for values in logits:
        global_auc = float(roc_auc_score(labels, values))
        spec = [specificity_at_recall(labels, values, cutoff) for cutoff in (0.80, 0.90, 0.95)]
        vendor_auc = []
        for name in np.unique(vendors):
            subset = vendors == name
            if len(np.unique(labels[subset])) == 2:
                vendor_auc.append(roc_auc_score(labels[subset], values[subset]))
        within = float(np.mean(vendor_auc)) if vendor_auc else global_auc
        score = 0.60 * global_auc + 0.25 * float(np.mean(spec)) + 0.15 * within
        results.append({"auroc": global_auc, "specificity_at_recall": spec, "within_vendor_auc": within, "score": score})
    overall = 0.55 * results[0]["score"] + 0.45 * results[1]["score"]
    return {"score": overall, "clean": results[0], "degraded": results[1]}


def scan_logits(model, volumes, train=False):
    patients, conditions, views = volumes.shape[:3]
    features = classifier_input(volumes.reshape(-1, *volumes.shape[3:]), channels=3)
    if train:
        features = scanner_augmented(features)
    with amp(PRECISION):
        return model(features).view(patients, conditions).T


@torch.inference_mode()
def tuning_logits(model, batches):
    model.eval()
    measured = [(scan_logits(model, volume).cpu().numpy(), target.numpy(), vendor.numpy())
                for volume, target, vendor, _ in batches]
    scores, labels, vendors = zip(*measured)
    return np.concatenate(scores, axis=1).astype(np.float64), np.concatenate(labels), np.concatenate(vendors)


def load_member(run, objective):
    model = SpatialClassifier().to(DEVICE)
    model.load_state_dict(load_checkpoint(run / f"classifier_{objective}_best.pt")["model"])
    return model.eval()


def fit_classifier(args, objective, training, tuning):
    torch.manual_seed(SEED)
    model = SpatialClassifier().to(DEVICE)
    import_weights = load_checkpoint(args.prior / "classifier_global_best.pt")["model"]
    model.load_state_dict(import_weights, strict=False)
    config = {"objective": objective, "epochs": args.epochs, "batch": args.batch, "patience": args.patience,
              "min_epochs": args.min_epochs, "prior": str(args.prior), "precision": PRECISION}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)
    name = f"classifier_{objective}"
    start, history, best, best_epoch = initialize_fit(model, optimizer, scheduler, args.run, name, config)
    if start == 0:
        initial = acquisition_score(*tuning_logits(model, tuning))
        best = initial["score"]
        save_checkpoint(args.run / f"{name}_best.pt", {"model": model.state_dict(), "epoch": 0, "config": config})
        LOGGER.info("%s initial tuning score %.4f", name, best)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    for epoch in range(start, args.epochs):
        if epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
            LOGGER.info("Early stopped %s at epoch %d; selected epoch %d", name, epoch, best_epoch)
            break
        began = time.monotonic()
        model.train()
        sum_loss = torch.zeros((), device=DEVICE)
        seen = 0
        for volume, label, vendor, weights in training:
            label, vendor, weights = (value.to(DEVICE, non_blocking=True) for value in (label, vendor, weights))
            optimizer.zero_grad(set_to_none=True)
            estimated = scan_logits(model, volume, train=True)
            target = label.expand_as(estimated)
            bce = F.binary_cross_entropy_with_logits(estimated, target, reduction="none")
            agreement = (estimated[0].sigmoid() - estimated[1].sigmoid()).square().mean()
            classification = bce
            if objective == "focal":
                error_probability = -torch.expm1(-bce)
                classification = (0.35 + 0.65 * error_probability.pow(1.5)) * bce
            loss = (classification * weights).mean() / weights.mean() + 0.25 * agreement
            if objective == "focal":
                loss = loss + 0.25 * hard_pair_loss(estimated, label, vendor)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            sum_loss += loss.detach() * len(label)
            seen += len(label)
        result = acquisition_score(*tuning_logits(model, tuning))
        train_loss = sum_loss.item() / seen
        if not np.isfinite([train_loss, result["score"]]).all():
            raise RuntimeError(f"Non-finite {name} statistics")
        improved = result["score"] > best
        if improved:
            best, best_epoch = result["score"], epoch + 1
        scheduler.step()
        history.append({"epoch": epoch + 1, "train_loss": train_loss, **result,
                        "peak_gpu_gib": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,
                        "seconds": round(time.monotonic() - began, 2)})
        commit_epoch(args.run, name, model, optimizer, scheduler, config, history, best, improved, best_epoch=best_epoch)
        LOGGER.info("%s epoch %d/%d, loss %.4f, AUROC %.3f/%.3f, high-recall score %.4f, %.1fs, best %d, max ETA ~%.0fs",
                    name, epoch + 1, args.epochs, train_loss, result["clean"]["auroc"], result["degraded"]["auroc"],
                    result["score"], history[-1]["seconds"], best_epoch, remaining_seconds(history, args.epochs))


@torch.inference_mode()
def prior_tuning(args, tune):
    pipeline = load_v3(args.prior)
    values = []
    for case in tune:
        ct = np.load(pair_cache(args.run, case), mmap_mode="r")[0]
        header = nib.load(case.plain).header
        cta = synthesize_grid(pipeline.generator, ct, PRECISION, FORMAT, 96)
        degraded, degraded_cta = simulate_acquisition(pipeline.generator, ct, case.key, 96)
        values.append([pipeline.probability(ct, cta, header), pipeline.probability(degraded, degraded_cta, header)])
    return logit(np.clip(np.array(values).T, 1e-6, 1 - 1e-6))


def select_classifier(args, tune, tuning):
    bce, labels, vendors = tuning_logits(load_member(args.run, "bce"), tuning)
    focal, _, _ = tuning_logits(load_member(args.run, "focal"), tuning)
    prior = prior_tuning(args, tune)
    weights = [(1, 0, 0), (0, 1, 0), (0.5, 0.5, 0), (0.5, 0, 0.5),
               (0, 0.5, 0.5), (0.25, 0.25, 0.5), (0, 0, 1)]
    members = np.stack((bce, focal, prior))
    # Normalize each logit scale using only the paired tuning cases.
    means = members.mean(axis=(1, 2))
    scales = members.std(axis=(1, 2)).clip(min=0.1)
    standardized = (members - means[:, None, None]) / scales[:, None, None]
    combined = np.einsum("wm,mcp->wcp", weights, standardized)
    results = [acquisition_score(data, labels, vendors) for data in combined]
    best = int(np.argmax([row["score"] for row in results]))
    selected = combined[best]
    affine = calibrate_logits(selected.ravel(), np.tile(labels, 2))
    probabilities = expit(selected * affine["scale"] + affine["bias"])
    unique = np.unique(probabilities)
    cutoffs = np.r_[0.0, (unique[1:] + unique[:-1]) / 2, 1.0]
    tn = probabilities[None] < cutoffs[:, None, None]
    sensitivity = (~tn[:, :, labels == 1]).mean(axis=2)
    specificity = tn[:, :, labels == 0].mean(axis=2)
    index = np.flatnonzero(sensitivity.min(axis=1) >= RECALL_TARGET)[-1]
    result = {"weights": list(weights[best]), "candidates": weights, "tuning_metrics": results,
              "member_names": ["bce", "focal", "v3"], "member_means": means.tolist(), "member_scales": scales.tolist(),
              "calibration": affine, "threshold": float(cutoffs[index]), "recall_target": RECALL_TARGET,
              "tune_sensitivity": sensitivity[index].tolist(), "tune_specificity": specificity[index].tolist()}
    write_json(args.run / "probability_rule.json", result)
    LOGGER.info("Frozen classifier weights %s and threshold %.6f", weights[best], cutoffs[index])


def train(args, fit, tune):
    vendors = development_vendors(fit + tune)
    counts = {}
    for case in fit:
        key = (vendors[case.key], case.label)
        counts[key] = counts.get(key, 0) + 1
    weights = {key: float(np.clip(len(fit) / (len(counts) * count), 0.5, 2.0)) for key, count in counts.items()}
    train_set = loader(BothViews(args.run, fit, vendors, weights), args.batch, args.workers, True)
    tune_set = loader(BothViews(args.run, tune, vendors, {}), args.batch, args.workers, False)
    for objective in ("bce", "focal"):
        fit_classifier(args, objective, train_set, tune_set)
    select_classifier(args, tune, tune_set)


@dataclass(frozen=True)
class Pipeline:
    generator: nn.Module
    models: tuple
    prior: object
    rule: dict

    @torch.inference_mode()
    def probability(self, plain, synthetic, header, prior_synthetic=None, member_logits=None):
        logits = np.zeros(3)
        logits[:2] = spatial_logits(self.models, plain, synthetic, header) if member_logits is None else member_logits
        if self.prior:
            if prior_synthetic is None:
                prior_synthetic = synthesize_grid(self.prior.generator, plain, PRECISION, FORMAT, 96)
            prior_score = self.prior.probability(plain, prior_synthetic, header)
            logits[2] = logit(np.clip(prior_score, 1e-6, 1 - 1e-6))
        normalized = (logits - self.rule["member_means"]) / self.rule["member_scales"]
        affine = self.rule["calibration"]
        return float(expit(np.dot(normalized, self.rule["weights"]) * affine["scale"] + affine["bias"]))


@torch.inference_mode()
def spatial_logits(models, plain, synthetic, header):
    if not any(models):
        return [0.0] * len(models)
    features = classifier_input(view_grids(plain, synthetic, header), channels=3)
    with amp(PRECISION):
        return [model(features).item() if model is not None else 0.0 for model in models]


def load_pipeline(args):
    rule = json.loads((args.run / "probability_rule.json").read_text())
    members = tuple(load_member(args.run, obj) if weight else None
                    for obj, weight in zip(("bce", "focal"), rule["weights"]))
    prior = load_v3(args.prior) if rule["weights"][2] else None
    return Pipeline(load_generator(args.run), members, prior, rule)


def local_edge_errors(plain, target, predictions, header):
    """Measure axial gradient error at strong reference edges in the soft-tissue window."""
    _, window = physical_windows(plain, header)
    context = torch.tensor(np.ascontiguousarray(plain[window]), device=DEVICE)
    reference = torch.tensor(np.ascontiguousarray(target[window]), device=DEVICE, dtype=torch.float32)
    tissue = (context > -175) & (context < 300)
    views = [prediction[window].float() for prediction in predictions]
    total = torch.zeros(len(views), device=DEVICE)
    count = torch.zeros((), dtype=torch.long, device=DEVICE)
    for axis in (-1, -2):
        oriented_tissue = tissue.movedim(axis, -1)
        actual_gradient = reference.diff(dim=axis)
        edges = (oriented_tissue[..., 1:] & oriented_tissue[..., :-1]).movedim(-1, axis)
        edges &= actual_gradient.abs() >= 30
        for i, prediction in enumerate(views):
            total[i] += ((prediction.diff(dim=axis) - actual_gradient).abs() * edges).sum()
        count += edges.sum()
    return (total / count.clamp_min(1)).tolist()


@torch.inference_mode()
def validate(args, pipeline, cases):
    manifest = json.loads((args.run / "data_manifest.json").read_text())["source_signature"]
    if any(source_signature(case) != manifest[case.key] for case in cases):
        raise ValueError("Validation sources differ from the cached data")
    objectives = ("bce", "focal")
    ablation_models = tuple(model if model is not None else load_member(args.run, objective)
                            for objective, model in zip(objectives, pipeline.models))
    baseline_generator = pipeline.prior.generator if pipeline.prior else v3_generator(
        load_checkpoint(args.prior / "generator_blend.pt"))
    rows = []
    with ThreadPoolExecutor(max_workers=4) as reader:
        for i, (case, (native, header, reference)) in enumerate(zip(cases, reader.map(load_pair, cases)), 1):
            compact = np.load(pair_cache(args.run, case), mmap_mode="r")
            plain = compact[0]
            synthetic = synthesize_grid(pipeline.generator, plain, PRECISION, FORMAT, args.batch)
            baseline = synthesize_grid(baseline_generator, plain, PRECISION, FORMAT, args.batch)
            baseline_edges, new_edges = local_edge_errors(plain, compact[1], (baseline, synthetic), header)
            original_logits = spatial_logits(ablation_models, plain, synthetic, header)
            probability = pipeline.probability(plain, synthetic, header, baseline, original_logits)
            metric = ImageMetrics()
            for slab, original, output in reconstruct_native(native, plain, synthetic, header, args.native_batch):
                target = torch.tensor(np.ascontiguousarray(reference[slab]), dtype=torch.float32, device=DEVICE)
                metric.add(output, original, target)
            coarse, positions = degraded_grid(plain, case.key)
            restored = restore_axial(torch.as_tensor(coarse, device=DEVICE), positions, len(plain)).round().short().cpu().numpy()
            coarse_cta = restore_axial(synthesize_grid(pipeline.generator, coarse, PRECISION, FORMAT, args.batch),
                                       positions, len(plain))
            prior_coarse = None
            if pipeline.prior:
                prior_coarse = restore_axial(synthesize_grid(pipeline.prior.generator, coarse, PRECISION, FORMAT, args.batch),
                                            positions, len(plain))
            coarse_logits = spatial_logits(ablation_models, restored, coarse_cta, header)
            degraded_probability = pipeline.probability(restored, coarse_cta, header, prior_coarse, coarse_logits)
            coarse_mae = (coarse_cta - torch.as_tensor(compact[1].copy(), device=DEVICE)).abs().mean().item()
            rows.append({"case_id": case.key, "label": case.label, "probability": probability,
                         "degraded_probability": degraded_probability, "degraded_grid_mae_hu": coarse_mae,
                         "v3_local_edge_mae_hu": baseline_edges, "v4_local_edge_mae_hu": new_edges,
                         **dict(zip(("bce_logit", "focal_logit"), original_logits)),
                         **dict(zip(("degraded_bce_logit", "degraded_focal_logit"), coarse_logits)), **metric.result()})
            if i % 5 == 0:
                LOGGER.info("Validated %d/%d patients in both acquisitions", i, len(cases))
    threshold = pipeline.rule["threshold"]
    labels = np.array([row["label"] for row in rows])
    result = {"cases": len(rows), "generation": average_fields(rows, metric.result()),
              "degraded_grid_mae_hu": float(np.mean([row["degraded_grid_mae_hu"] for row in rows])),
              "soft_tissue_edge_gradient": average_fields(rows, ("v3_local_edge_mae_hu", "v4_local_edge_mae_hu"))}
    for key, field in (("classification", "probability"), ("degraded_classification", "degraded_probability")):
        scores = np.array([row[field] for row in rows])
        values = classification_metrics(labels, scores, threshold, SEED)
        values["roc_specificity_at_recall_90"] = specificity_at_recall(labels, scores, RECALL_TARGET)
        result[key] = values
    result["classifier_ablation"] = {}
    for objective in objectives:
        result["classifier_ablation"][objective] = {}
        for name, prefix in (("clean", ""), ("degraded", "degraded_")):
            scores = np.array([row[f"{prefix}{objective}_logit"] for row in rows])
            result["classifier_ablation"][objective][name] = {
                "auroc": float(roc_auc_score(labels, scores)),
                "roc_specificity_at_recall_90": specificity_at_recall(labels, scores, RECALL_TARGET),
            }
    destination = args.run / "validation"
    destination.mkdir(exist_ok=True)
    write_csv(destination / "case_metrics.csv", rows)
    write_json(destination / "metrics.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "validate", "predict"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=V3)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--native-batch", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--plain-dir", type=Path, default=Path("/root/bs/data/test/plain"))
    parser.add_argument("--organizer-dir", type=Path, help="Export the three-column submission into this directory")
    args = parser.parse_args()
    if min(args.batch, args.native_batch, args.min_epochs, args.patience) < 1 or args.epochs < args.min_epochs:
        parser.error("Specify positive batch and epoch sizes")
    if args.organizer_dir is not None and args.stage != "predict":
        parser.error("--organizer-dir is available only for prediction")
    if args.organizer_dir is not None and args.organizer_dir.resolve() == (args.run / "submission").resolve():
        parser.error("--organizer-dir must differ from the previous two-column submission directory")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(
                            args.run / "logs" / f"v4_{args.stage}.log", encoding="utf-8")])
    setup_cuda(SEED, LOGGER.info)
    start = time.monotonic()
    fit, tune, cases = split_cases(args.run)
    if args.stage == "prepare":
        choose_generator(args, tune)
        prepare(args, fit, tune, load_generator(args.run))
    elif args.stage == "train":
        train(args, fit, tune)
    elif args.stage == "validate":
        validate(args, load_pipeline(args), cases)
    else:
        predict(args, load_pipeline(args), organizer_dir=args.organizer_dir)
    LOGGER.info("Finished %s in %.1fs", args.stage, time.monotonic() - start)


if __name__ == "__main__":
    main()
