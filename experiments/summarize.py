"""
summarize.py
------------
Collects every finished run into one CSV per stage, and prints a quick table of
the final results (mean ± SD test accuracy over seeds).

Writes:
  results/tune_runs.csv     one row per stage-1 run
  results/augtune_runs.csv  one row per stage-1b run
  results/final_runs.csv    one row per stage-2 run

Send those CSVs plus results/best_hparams.json and results/best_augs.json.

Run:  python -m experiments.summarize
"""

import argparse
import json
from pathlib import Path

import pandas as pd

CONFIG_ORDER = ["no_augmentation", "gaussian_blur", "random_erasing", "horizontal_flip",
                "blur_and_erasing", "blur_and_flip", "erasing_and_flip", "all_augmentations"]


def collect(stage_dir: Path) -> pd.DataFrame:
    rows = []
    for path in stage_dir.rglob("results.json"):
        r = json.loads(path.read_text())
        hp, m = r["hyperparameters"], r["metrics"]
        domain = path.relative_to(stage_dir).parts[0]
        rows.append({
            "domain": domain,
            "config": r["experiment"],
            "augmentations": "+".join(r.get("augmentations", [])) or "none",
            **r.get("augmentation_params", {}),
            "lr": hp["learning_rate"],
            "batch_size": hp["batch_size"],
            "weight_decay": hp["weight_decay"],
            "epochs": hp["epochs"],
            "seed": hp["seed"],
            "best_epoch": m["best_epoch"],
            "best_val_accuracy": m["best_val_accuracy"],
            "test_accuracy": m["accuracy"],
            "test_macro_f1": m["macro_f1"],
            "test_weighted_f1": m["f1"],
            "silhouette_test_accuracy": m.get("silhouette_test_accuracy"),
            "silhouette_test_macro_f1": m.get("silhouette_test_macro_f1"),
            "final_train_accuracy": r["history"][-1]["train_accuracy"],
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["config"] = pd.Categorical(df["config"], CONFIG_ORDER, ordered=True)
        df = df.sort_values(["domain", "config", "lr", "batch_size", "weight_decay", "seed"])
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    for stage in ["tune", "augtune", "final"]:
        df = collect(results_dir / stage)
        if df.empty:
            print(f"No {stage} runs found.")
            continue
        out = results_dir / f"{stage}_runs.csv"
        df.to_csv(out, index=False)
        print(f"Saved {len(df)} {stage} runs to {out}")

    final = collect(results_dir / "final")
    if final.empty:
        return
    print("\nFinal results, test accuracy mean ± SD over seeds:")
    for domain, group in final.groupby("domain"):
        print(f"\n  {domain}")
        cols = ["test_accuracy"] + (["silhouette_test_accuracy"] if group["silhouette_test_accuracy"].notna().any() else [])
        table = group.groupby("config", observed=True)[cols].agg(["mean", "std", "count"])
        for config, row in table.iterrows():
            parts = [f"{col.replace('_', ' ')}: {row[(col, 'mean')]:.1%} ± {row[(col, 'std')]:.1%}" for col in cols]
            print(f"    {config:17s} n={int(row[(cols[0], 'count')])}  " + "  |  ".join(parts))


if __name__ == "__main__":
    main()
