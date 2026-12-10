"""
select_augs.py
--------------
Reads every stage-1b ("augtune") run and picks each augmentation's strength
from VALIDATION accuracy only (mean over seeds; ties broken by lower validation
loss). Test accuracy is never read here.

For context it also prints, at the same training setting, the no-augmentation
baseline and the default strength that stage 1 used, both from stage 1.

Writes:
  results/augtune_summary.csv  one row per strength option
  results/best_augs.json       chosen strengths, read by run_grid.py final

Horizontal flip has no strength to tune; it stays at p = 0.5.

Run:  python -m experiments.select_augs
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PARAMS = {
    "gaussian_blur": ["blur_kernel", "blur_sigma_max", "blur_p"],
    "random_erasing": ["erasing_scale_max", "erasing_p"],
}


def load_runs(stage_dir: Path) -> pd.DataFrame:
    rows = []
    for path in stage_dir.rglob("results.json"):
        r = json.loads(path.read_text())
        hp, m = r["hyperparameters"], r["metrics"]
        rows.append({
            "config": r["experiment"],
            **r.get("augmentation_params", {}),
            "lr": hp["learning_rate"], "batch_size": hp["batch_size"], "weight_decay": hp["weight_decay"],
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

    runs = load_runs(results_dir / "augtune")
    if runs.empty:
        sys.exit(f"No augtune results under {results_dir / 'augtune'}. Run 'python -m experiments.run_grid augtune' first.")
    shared = json.loads((results_dir / "best_hparams.json").read_text())["shared"]

    # Stage-1 runs at the same training setting, for context.
    tune = load_runs(results_dir / "tune")
    if not tune.empty:
        tune = tune[(tune["lr"] == shared["lr"]) & (tune["batch_size"] == shared["batch_size"])
                    & (tune["weight_decay"] == shared["weight_decay"])]

    def context(config: str) -> str:
        if tune.empty or config not in set(tune["config"]):
            return "n/a"
        vals = tune[tune["config"] == config]["best_val_accuracy"]
        return f"{vals.mean():.1%} ± {vals.std():.1%} (n={len(vals)})"

    print(f"Training setting (from stage 1): lr={shared['lr']:g} bs={shared['batch_size']} "
          f"wd={shared['weight_decay']:g}")
    print(f"No augmentation at this setting (validation): {context('no_augmentation')}\n")

    best_augs = {"horizontal_flip": {"flip_p": 0.5}}
    summaries = []
    for config, cols in PARAMS.items():
        group = runs[runs["config"] == config]
        if group.empty:
            print(f"WARNING: no augtune runs for {config}.")
            continue
        table = (group.groupby(cols)
                 .agg(val_acc_mean=("best_val_accuracy", "mean"), val_acc_sd=("best_val_accuracy", "std"),
                      val_loss_mean=("best_val_loss", "mean"), best_epoch_mean=("best_epoch", "mean"),
                      seeds=("seed", "nunique"))
                 .reset_index()
                 .sort_values(["val_acc_mean", "val_loss_mean"], ascending=[False, True]))
        summaries.append(table.assign(config=config))
        print(f"{config} (stage-1 default strength: {context(config)})")
        for i, r in enumerate(table.itertuples()):
            settings = ", ".join(f"{c}={getattr(r, c):g}" for c in cols)
            print(f"  {'->' if i == 0 else '  '} {settings:52s} val {r.val_acc_mean:.1%} ± {r.val_acc_sd:.1%}"
                  f"  best epoch ~{r.best_epoch_mean:.0f}  (n={r.seeds})")
        top = table.iloc[0]
        best_augs[config] = {c: (int(top[c]) if c == "blur_kernel" else float(top[c])) for c in cols}
        spread = table["val_acc_mean"].max() - table["val_acc_mean"].min()
        print(f"   All options span {spread:.1%}; one validation image = {1 / 59:.1%}.\n")

    pd.concat(summaries).to_csv(results_dir / "augtune_summary.csv", index=False)
    (results_dir / "best_augs.json").write_text(json.dumps(best_augs, indent=2))
    print("Chosen strengths:")
    for name, params in best_augs.items():
        print(f"  {name}: " + ", ".join(f"{k}={v:g}" for k, v in params.items()))
    print(f"Saved {results_dir / 'best_augs.json'} and {results_dir / 'augtune_summary.csv'}.")


if __name__ == "__main__":
    main()
