"""Run V5 from development caches through validation, freeze, and old Test200."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from aorta_v5_prior import COHORT_ROOTS, V4, V5, cohort
from roi_e07_evaluate import COMMIT, EVAL, RUN as E07_RUN, ROI_KEYS
from roi_e07_reference import PROJECT

ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
LOGS = V5 / "logs"
PYTHON = sys.executable
MODEL = "code/aorta_v5.py"


def status(path):
    return json.loads(path.read_text(encoding="utf-8"))


def start(arguments, log):
    with (LOGS / f"{log}.log").open("a", encoding="utf-8") as stream:
        stream.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(arguments)}\n")
        stream.flush()
        return subprocess.Popen(arguments, cwd=PROJECT, env=ENV, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)


def check(job, name):
    code = job.poll()
    if code not in (None, 0):
        raise RuntimeError(f"{name} exited with status {code}. See {LOGS / (name + '.log')}")
    return code == 0


def finish(job, name):
    job.wait()
    check(job, name)


def wait_development():
    expected = {split: [V5 / "patch_cache" / split / f"{key}.npz" for key, _ in cohort(split)]
                for split in ("train", "val")}
    previously = None
    changed = time.monotonic()
    while True:
        counts = {split: sum(path.is_file() for path in paths) for split, paths in expected.items()}
        if counts != previously:
            print(json.dumps({"stage": "development_caches", **counts}), flush=True)
            previously = counts
            changed = time.monotonic()
        if all(counts[split] == len(paths) for split, paths in expected.items()):
            return
        if time.monotonic() - changed > 8 * 60:
            raise RuntimeError(f"Development cache stalled at {counts}. See preparation logs in {LOGS}")
        time.sleep(10)


def candidate_evaluation(split, whole, priors=None):
    destination = V5 / "predictions" / split / "synthetic_cta"
    out = V5 / "evaluation" / split
    ready = V5 / "predictions" / split / "complete.json"
    if ready.exists():
        ready.unlink()
    scorer_args = [PYTHON, "-u", "code/roi_e07_evaluate.py", "--split", split,
                   "--prediction-dir", str(destination), "--output", str(out), "--workers", "2",
                   "--prediction-ready", str(ready)]
    if whole:
        scorer_args += ["--whole", "candidate"]
    inference = start([PYTHON, "-u", MODEL, "infer", "--split", split,
                       "--output", str(destination), "--watch"], f"infer_{split}")
    evaluator = start(scorer_args, f"evaluate_{split}")
    try:
        while True:
            for name, job in priors or ():
                check(job, name)
            check(evaluator, f"evaluate_{split}")
            if check(inference, f"infer_{split}"):
                break
            time.sleep(5)
        EVAL.atomic_json(ready, {"count": len(cohort(split)), "path": str(destination)})
        finish(evaluator, f"evaluate_{split}")
    finally:
        for job in (inference, evaluator):
            if job.poll() is None:
                job.terminate()
                job.wait()
    scores = status(out / "summary.json")
    if scores["status"] != "COMPLETE" or scores["models"]["candidate"]["cases"] != len(cohort(split)):
        raise RuntimeError(f"{split} evaluation is incomplete. See {out / 'case_qc.csv'}")
    return scores["models"]["candidate"]["metrics"]


def supplementary_val():
    command = [PYTHON, "-u", "code/roi_e07_evaluate.py", "--split", "val",
               "--prediction-dir", str(V5 / "predictions/val/synthetic_cta"),
               "--output", str(V5 / "evaluation/val"), "--whole", "candidate", "--workers", "2"]
    return start(command, "evaluate_val_whole")


def package(selected):
    from submission_cta import package as package_submission

    original = V4 / "organizer_submission"
    if selected == "v4":
        return {"nifti_zip": str(original / "cta_images_v4.zip"), "classification_csv": str(original / "predictions.csv")}
    folder = V5 / "organizer_submission"
    folder.mkdir(parents=True, exist_ok=True)
    images = folder / "synthetic_cta"
    if not images.is_symlink():
        images.symlink_to(V5 / "predictions/test/synthetic_cta", target_is_directory=True)
    csv = folder / "predictions.csv"
    shutil.copyfile(original / "predictions.csv", csv)
    package_submission(V5, COHORT_ROOTS["test"], "cta_images_v5.zip", folder, V4 / "probability_rule.json")
    return {"nifti_zip": str(folder / "cta_images_v5.zip"), "classification_csv": str(csv)}


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    wait_development()
    if not (V5 / "training_complete.json").is_file():
        args = [PYTHON, "-u", MODEL, "train", "--epochs", "24", "--min-epochs", "10",
                "--patience", "6", "--batch", "64", "--patches", "12", "--workers", "4"]
        finish(start(args, "train"), "train")
    path = V5 / "frozen_selection.json"
    if path.is_file():
        freeze = status(path)
    else:
        candidate = candidate_evaluation("val", whole=False)
        baseline = status(E07_RUN / "evaluation/val/formal/summary.json")["models"]["v4"]["metrics"]
        mae, _, ssim = ROI_KEYS
        best = "v5" if candidate[mae] < baseline[mae] and candidate[ssim] >= baseline[ssim] else "v4"
        freeze = {"selected": best, "cohort": "Val40", "reference_commit": COMMIT, "v4": baseline, "v5": candidate,
                  "rule": "V5 requires lower ROI MAE and at least V4 ROI SSIM on Val40",
                  "checkpoint": str(V5 / "refiner_best.pt"), "checkpoint_sha256": EVAL.sha256(V5 / "refiner_best.pt"),
                  "classifier": "V4 frozen official output"}
        EVAL.atomic_json(path, freeze)
    selected = freeze["selected"]
    if freeze["checkpoint_sha256"] != EVAL.sha256(V5 / "refiner_best.pt"):
        raise RuntimeError("Frozen V5 checkpoint was modified")
    print(json.dumps({"stage": "selection", **freeze}, ensure_ascii=False), flush=True)
    val_scores = status(V5 / "evaluation/val/summary.json")
    full_val = supplementary_val() if selected == "v5" and not val_scores.get("whole_model") else None
    priors = []
    try:
        for shard in range(6):
            name = f"prior_test_{shard}"
            args = [str(E07_RUN / ".venv/bin/python"), "-u", "code/aorta_v5_prior.py", "--split", "test",
                    "--shard", str(shard), "--shards", "6"]
            priors.append((name, start(args, name)))
        candidate_evaluation("test", whole=selected == "v5", priors=priors)
        for name, job in priors:
            finish(job, name)
        if full_val:
            finish(full_val, "evaluate_val_whole")
    finally:
        remaining = [job for _, job in priors] + ([full_val] if full_val else [])
        for job in remaining:
            if job.poll() is None:
                job.terminate()
                job.wait()
    artifacts = package(selected)
    EVAL.atomic_json(V5 / "completed.json", {"selected": selected, **artifacts})
    from aorta_v5_report import write_report

    write_report()


if __name__ == "__main__":
    main()
