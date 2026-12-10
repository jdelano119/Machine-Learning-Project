"""
run_grid.py
-----------
Runs many training jobs in parallel for the two stages of the study.

  Stage 1, "tune": a hyperparameter sweep. Every combination of learning rate,
      batch size and weight decay is trained for each base configuration
      (no augmentation, blur, erasing, flip) with several seeds. Only the
      VALIDATION accuracy is used later to pick hyperparameters.

  Stage 1b, "augtune": augmentation strength. With the shared training
      setting from stage 1 fixed, each augmentation is tried at several
      strengths (blur: 3 strengths x 2 probabilities; erasing: 3 patch sizes x
      2 probabilities). Again only VALIDATION accuracy is used, by
      select_augs.py, to pick each augmentation's strength.

  Stage 2, "final": all 8 augmentation configurations, trained with the chosen
      training setting (results/best_hparams.json) and each augmentation's
      chosen strength (results/best_augs.json), with more seeds. Runs on colour images (also scored on
      silhouettes, so one training run answers both) and on silhouettes.

Each job is one call to model_training.train in its own process, limited to
--threads CPU threads. Finished jobs are skipped, so you can stop the script
(Ctrl+C) and start it again later without losing work.

Examples (from the repo root, with the virtual environment active):
    python -m experiments.run_grid tune --dry-run       # list jobs, run nothing
    python -m experiments.run_grid tune
    python -m experiments.select_hparams
    python -m experiments.run_grid augtune
    python -m experiments.select_augs
    python -m experiments.run_grid final
    python -m experiments.summarize
"""

import argparse
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE_CONFIGS = ["no_augmentation", "gaussian_blur", "random_erasing", "horizontal_flip"]
COMBO_CONFIGS = ["blur_and_erasing", "blur_and_flip", "erasing_and_flip", "all_augmentations"]
ALL_CONFIGS = BASE_CONFIGS + COMBO_CONFIGS

# Which augmentations each configuration applies (matches AUGMENTATION_EXPERIMENTS in train.py).
CONFIG_AUGS = {
    "no_augmentation": [],
    "gaussian_blur": ["gaussian_blur"],
    "random_erasing": ["random_erasing"],
    "horizontal_flip": ["horizontal_flip"],
    "blur_and_erasing": ["gaussian_blur", "random_erasing"],
    "blur_and_flip": ["gaussian_blur", "horizontal_flip"],
    "erasing_and_flip": ["random_erasing", "horizontal_flip"],
    "all_augmentations": ["gaussian_blur", "random_erasing", "horizontal_flip"],
}

# Stage 1b strength levels. Blur: (kernel size, maximum sigma). Erasing: maximum patch fraction.
BLUR_STRENGTHS = {"weak": (3, 1.0), "medium": (5, 1.5), "strong": (9, 3.0)}
ERASING_SIZES = [0.1, 0.2, 0.33]
AUG_PROBABILITIES = [0.5, 1.0]

# Short names for folder tags.
AUG_SHORT = {"blur_kernel": "k", "blur_sigma_max": "s", "blur_p": "bp",
             "erasing_scale_max": "es", "erasing_p": "ep", "flip_p": "fp"}

# Approximate peak memory of one training process (measured ~1.2 GB) plus headroom.
MEMORY_PER_JOB_GB = 1.4


def hp_tag(lr: float, batch_size: int, weight_decay: float) -> str:
    """Folder name for one hyperparameter setting, e.g. 'lr0.001_bs32_wd0'."""
    return f"lr{lr:g}_bs{batch_size}_wd{weight_decay:g}"


def aug_tag(aug: dict) -> str:
    """Folder name for augmentation-strength overrides, e.g. 'k5_s1.5_bp0.5'; 'default' if none."""
    if not aug:
        return "default"
    return "_".join(f"{AUG_SHORT[key]}{value:g}" for key, value in aug.items())


def load_json(args, name: str, hint: str) -> dict:
    path = Path(args.results_dir) / name
    if not path.exists():
        sys.exit(f"{path} not found. Run '{hint}' first.")
    return json.loads(path.read_text())


def default_jobs(threads: int) -> int:
    """How many jobs fit at once: limited by CPU cores and by available memory."""
    by_cpu = max(1, (os.cpu_count() or 1) // threads)
    by_mem = by_cpu
    try:
        with open("/proc/meminfo") as file:
            info = {line.split(":")[0]: int(line.split()[1]) for line in file}
        available_gb = info.get("MemAvailable", 0) / 1024 / 1024
        by_mem = max(1, int(available_gb // MEMORY_PER_JOB_GB))
    except OSError:
        pass  # not Linux; fall back to the CPU limit
    return min(by_cpu, by_mem)


def build_tune_jobs(args) -> list:
    """One job per (config, lr, batch size, weight decay, seed), colour images only."""
    configs = BASE_CONFIGS if args.configs == "base" else ALL_CONFIGS
    jobs = []
    for config, lr, bs, wd, seed in itertools.product(
        configs, args.lrs, args.batch_sizes, args.weight_decays, args.seeds
    ):
        jobs.append(
            dict(stage="tune", domain="original_to_original", config=config,
                 lr=lr, bs=bs, wd=wd, seed=seed, extra_test=None, aug={})
        )
    return jobs


def build_augtune_jobs(args) -> list:
    """Blur and erasing at several strengths, with the shared training setting fixed."""
    hp = load_json(args, "best_hparams.json", "python -m experiments.select_hparams")["shared"]
    variants = []
    for (kernel, sigma), p in itertools.product(BLUR_STRENGTHS.values(), AUG_PROBABILITIES):
        variants.append(("gaussian_blur", {"blur_kernel": kernel, "blur_sigma_max": sigma, "blur_p": p}))
    for scale, p in itertools.product(ERASING_SIZES, AUG_PROBABILITIES):
        variants.append(("random_erasing", {"erasing_scale_max": scale, "erasing_p": p}))
    jobs = []
    for (config, aug), seed in itertools.product(variants, args.seeds):
        jobs.append(dict(stage="augtune", domain="original_to_original", config=config,
                         lr=hp["lr"], bs=hp["batch_size"], wd=hp["weight_decay"],
                         seed=seed, extra_test=None, aug=aug))
    return jobs


def build_final_jobs(args) -> list:
    """All 8 configs x seeds x two domains, using the chosen hyperparameters and strengths."""
    best = load_json(args, "best_hparams.json", "python -m experiments.select_hparams")
    best_augs = load_json(args, "best_augs.json", "python -m experiments.select_augs")

    def aug_for(config: str) -> dict:
        # A combination uses each of its augmentations' own tuned strength.
        aug = {}
        for name in CONFIG_AUGS[config]:
            aug.update(best_augs[name])
        return aug

    def hparams_for(config: str) -> dict:
        if args.hparams == "shared":
            return best["shared"]
        if config not in best["per_config"]:
            sys.exit(
                f"No tuned hyperparameters for '{config}'. Either use --hparams shared, "
                f"or tune the combinations too: run_grid tune --configs all."
            )
        return best["per_config"][config]

    jobs = []
    for config, seed in itertools.product(ALL_CONFIGS, args.seeds):
        hp = hparams_for(config)
        # Colour training, scored on colour AND silhouette test images (Q1-Q4, Q5 transfer).
        jobs.append(dict(stage="final", domain="original_to_original", config=config,
                         lr=hp["lr"], bs=hp["batch_size"], wd=hp["weight_decay"],
                         seed=seed, extra_test="silhouette", aug=aug_for(config)))
        # Silhouette training and testing (Q5).
        jobs.append(dict(stage="final", domain="silhouette_to_silhouette", config=config,
                         lr=hp["lr"], bs=hp["batch_size"], wd=hp["weight_decay"],
                         seed=seed, extra_test=None, aug=aug_for(config)))
    return jobs


def job_dir(results_dir: str, job: dict) -> Path:
    return (Path(results_dir) / job["stage"] / job["domain"] / job["config"]
            / hp_tag(job["lr"], job["bs"], job["wd"]) / aug_tag(job["aug"]) / f"seed{job['seed']}")


def result_file(results_dir: str, job: dict) -> Path:
    # model_training.train writes <output-dir>/cnn/<experiment name>/results.json
    return job_dir(results_dir, job) / "cnn" / job["config"] / "results.json"


def job_command(args, job: dict) -> list:
    cmd = [
        sys.executable, "-m", "model_training.train",
        "--mode", "augmentations",
        "--manifest", args.manifest,
        "--data-root", args.data_root,
        "--output-dir", str(job_dir(args.results_dir, job)),
        "--model", "cnn",
        "--device", "cpu",
        "--epochs", str(args.epochs),
        "--batch-size", str(job["bs"]),
        "--lr", str(job["lr"]),
        "--weight-decay", str(job["wd"]),
        "--seed", str(job["seed"]),
        "--domain", job["domain"],
        "--augmentation-experiments", job["config"],
    ]
    for key, value in job["aug"].items():
        cmd += [f"--{key.replace('_', '-')}", str(value)]
    if job["extra_test"]:
        cmd += ["--extra-test-images", job["extra_test"]]
    if job["stage"] in ("tune", "augtune"):
        cmd += ["--no-artifacts"]  # no weights or confusion matrices for 100s of sweep runs
    return cmd


def run_all(args, jobs: list) -> None:
    pending = [job for job in jobs if not result_file(args.results_dir, job).exists()]
    print(f"{len(jobs)} jobs in stage '{args.stage}': {len(jobs) - len(pending)} already done, "
          f"{len(pending)} to run, {args.jobs} at a time, {args.threads} thread(s) each.")
    if args.dry_run:
        for job in pending[:10]:
            print("  " + " ".join(job_command(args, job)))
        if len(pending) > 10:
            print(f"  ... and {len(pending) - 10} more")
        return

    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               TQDM_DISABLE="1")  # no progress bars in the log files
    running, done, failed = [], 0, []
    start = time.time()

    def stop_children(*_):
        for proc, _, _ in running:
            proc.terminate()
        sys.exit("\nStopped. Finished jobs are kept; run the same command again to resume.")

    signal.signal(signal.SIGINT, stop_children)
    signal.signal(signal.SIGTERM, stop_children)

    queue = list(pending)
    while queue or running:
        while queue and len(running) < args.jobs:
            job = queue.pop(0)
            out = job_dir(args.results_dir, job)
            out.mkdir(parents=True, exist_ok=True)
            log = open(out / "log.txt", "w")
            proc = subprocess.Popen(job_command(args, job), stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((proc, job, log))
        time.sleep(2)
        still_running = []
        for proc, job, log in running:
            if proc.poll() is None:
                still_running.append((proc, job, log))
                continue
            log.close()
            done += 1
            ok = proc.returncode == 0 and result_file(args.results_dir, job).exists()
            if not ok:
                failed.append(job_dir(args.results_dir, job))
            elapsed = time.time() - start
            eta = elapsed / done * (len(pending) - done)
            print(f"[{done}/{len(pending)}] {job['domain']} {job['config']} "
                  f"{hp_tag(job['lr'], job['bs'], job['wd'])} {aug_tag(job['aug'])} seed{job['seed']}"
                  f"{'' if ok else '  FAILED'}"
                  f" | {elapsed / 60:.1f} min elapsed, ~{eta / 60:.0f} min left", flush=True)
        running = still_running

    print(f"\nFinished stage '{args.stage}' in {(time.time() - start) / 60:.1f} min. "
          f"{len(failed)} failed.")
    if failed:
        print("Failed jobs (see log.txt in each folder; rerun the same command to retry them):")
        for path in failed:
            print(f"  {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the hyperparameter sweep or the final experiments.")
    parser.add_argument("stage", choices=["tune", "augtune", "final"])
    parser.add_argument("--manifest", default="local/data/manifest.csv")
    parser.add_argument("--data-root", default="local/data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--epochs", type=int, default=40,
                        help="Maximum epochs; the best-validation epoch is kept (early-stopping style).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Default: 0 1 2 for tune and augtune, 0 1 2 3 4 for final.")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per job.")
    parser.add_argument("--jobs", type=int, default=None, help="Jobs at once. Default: fits CPUs and memory.")
    parser.add_argument("--dry-run", action="store_true", help="List the jobs without running them.")
    # Stage 1 grid
    parser.add_argument("--configs", choices=["base", "all"], default="base",
                        help="tune only: base = the 4 single configs; all = also tune the combinations.")
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3, 3e-3])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--weight-decays", type=float, nargs="+", default=[0.0, 1e-4])
    # Stage 2
    parser.add_argument("--hparams", choices=["shared", "tuned"], default="shared",
                        help="final only: shared = one setting for all configs; "
                             "tuned = each config's own best (needs tune --configs all).")
    args = parser.parse_args()

    if args.seeds is None:
        args.seeds = [0, 1, 2, 3, 4] if args.stage == "final" else [0, 1, 2]
    if args.jobs is None:
        args.jobs = default_jobs(args.threads)
    if not Path(args.manifest).exists():
        sys.exit(f"{args.manifest} not found. Copy your data folder here or pass --manifest/--data-root.")

    builders = {"tune": build_tune_jobs, "augtune": build_augtune_jobs, "final": build_final_jobs}
    jobs = builders[args.stage](args)
    run_all(args, jobs)


if __name__ == "__main__":
    main()
