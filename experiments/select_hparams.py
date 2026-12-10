"""
select_hparams.py
-----------------
Reads every stage-1 ("tune") run and picks hyperparameters from VALIDATION
accuracy only. Test accuracy is never read here, so the test set stays an
honest final check.

For each configuration and each hyperparameter setting it averages the
best-epoch validation accuracy over the seeds, then picks:
  - per_config: each configuration's own best setting.
  - shared:     the one setting with the highest validation accuracy averaged
                over the 4 base configurations. Using one setting for every
                configuration in stage 2 means differences between
                configurations come from the augmentations, not from tuning.
Ties are broken by the lower mean validation loss.

Writes:
  results/tune_summary.csv   one row per (config, setting): mean/SD validation accuracy etc.
  results/best_hparams.json  the chosen settings, read by run_grid.py final

Run:  python -m experiments.select_hparams
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BASE_CONFIGS = ["no_augmentation", "gaussian_blur", "random_erasing", "horizontal_flip"]
HP_COLS = ["lr", "batch_size", "weight_decay"]


def load_tune_runs(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in (results_dir / "tune").rglob("results.json"):
        r = json.loads(path.read_text())
        hp, m = r["hyperparameters"], r["metrics"]
        rows.append({
            "config": r["experiment"],
            "lr": hp["learning_rate"],
            "batch_size": hp["batch_size"],
            "weight_decay": hp["weight_decay"],
            "epochs": hp["epochs"],
            "seed": hp["seed"],
            "best_val_accuracy": m["best_val_accuracy"],
            "best_val_loss": m["best_val_loss"],
            "best_epoch": m["best_epoch"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    runs = load_tune_runs(results_dir)
    if runs.empty:
        sys.exit(f"No tune results under {results_dir / 'tune'}. Run 'python -m experiments.run_grid tune' first.")

    summary = (
        runs.groupby(["config"] + HP_COLS)
        .agg(val_acc_mean=("best_val_accuracy", "mean"),
             val_acc_sd=("best_val_accuracy", "std"),
             val_loss_mean=("best_val_loss", "mean"),
             best_epoch_mean=("best_epoch", "mean"),
             seeds=("seed", "nunique"))
        .reset_index()
    )
    summary.to_csv(results_dir / "tune_summary.csv", index=False)
    max_epochs = int(runs["epochs"].max())
    full_seeds = summary["seeds"].max()
    incomplete = summary[summary["seeds"] < full_seeds]
    if not incomplete.empty:
        print(f"WARNING: {len(incomplete)} config/setting pairs have fewer than {full_seeds} seeds "
              f"(unfinished or failed runs). Rerun 'run_grid tune' to fill them in.\n")

    def pick(df: pd.DataFrame) -> pd.Series:
        return df.sort_values(["val_acc_mean", "val_loss_mean"], ascending=[False, True]).iloc[0]

    def as_dict(row) -> dict:
        return {"lr": float(row["lr"]), "batch_size": int(row["batch_size"]),
                "weight_decay": float(row["weight_decay"])}

    per_config = {}
    print("Best setting per configuration (validation accuracy, mean over seeds):")
    for config, group in summary.groupby("config"):
        best = pick(group)
        per_config[config] = as_dict(best) | {
            "val_acc_mean": round(float(best["val_acc_mean"]), 4),
            "val_acc_sd": round(float(best["val_acc_sd"]), 4),
        }
        runner_up = group.sort_values("val_acc_mean", ascending=False).iloc[1:4]
        print(f"  {config:17s} lr={best['lr']:g} bs={int(best['batch_size'])} wd={best['weight_decay']:g}"
              f"  val {best['val_acc_mean']:.1%} ± {best['val_acc_sd']:.1%}"
              f"  best epoch ~{best['best_epoch_mean']:.0f}/{max_epochs}"
              f"  | next: " + ", ".join(f"{r.val_acc_mean:.1%}" for r in runner_up.itertuples()))

    base = summary[summary["config"].isin(BASE_CONFIGS)]
    shared_table = (
        base.groupby(HP_COLS)
        .agg(val_acc_mean=("val_acc_mean", "mean"), val_loss_mean=("val_loss_mean", "mean"),
             configs=("config", "nunique"), best_epoch_mean=("best_epoch_mean", "mean"))
        .reset_index()
    )
    shared_table = shared_table[shared_table["configs"] == shared_table["configs"].max()]
    shared_best = pick(shared_table)
    print("\nTop shared settings (validation accuracy averaged over the base configurations):")
    for r in shared_table.sort_values("val_acc_mean", ascending=False).head(5).itertuples():
        print(f"  lr={r.lr:g} bs={r.batch_size} wd={r.weight_decay:g}  {r.val_acc_mean:.1%}"
              f"  best epoch ~{r.best_epoch_mean:.0f}/{max_epochs}")

    # Warnings that suggest the grid or epoch budget should be widened.
    notes = []
    grid = {col: sorted(runs[col].unique()) for col in HP_COLS}
    for col in ["lr", "batch_size"]:
        if len(grid[col]) > 2 and shared_best[col] in (grid[col][0], grid[col][-1]):
            notes.append(f"The shared best {col} ({shared_best[col]:g}) is at the edge of the grid "
                         f"{[float(v) for v in grid[col]]}; the true best may lie beyond it.")
    if shared_best["best_epoch_mean"] >= 0.85 * max_epochs:
        notes.append(f"Best epochs average {shared_best['best_epoch_mean']:.0f} of {max_epochs}: "
                     "models may still be improving. Consider more --epochs.")
    spread = shared_table["val_acc_mean"].max() - shared_table["val_acc_mean"].sort_values().iloc[-min(5, len(shared_table))]
    notes.append(f"The top 5 shared settings are within {spread:.1%} of each other; one validation "
                 f"image is worth {1 / 59:.1%}, so close settings are effectively tied.")
    print("\nNotes:")
    for note in notes:
        print("  - " + note)

    best = {
        "shared": as_dict(shared_best) | {"val_acc_mean": round(float(shared_best["val_acc_mean"]), 4)},
        "per_config": per_config,
        "max_epochs": max_epochs,
        "selected_on": "mean best-epoch validation accuracy over seeds; ties by lower validation loss",
    }
    (results_dir / "best_hparams.json").write_text(json.dumps(best, indent=2))
    print(f"\nShared choice: lr={shared_best['lr']:g} bs={int(shared_best['batch_size'])} "
          f"wd={shared_best['weight_decay']:g}. Saved {results_dir / 'best_hparams.json'} "
          f"and {results_dir / 'tune_summary.csv'}.")


if __name__ == "__main__":
    main()
