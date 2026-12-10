"""
dataset_stats.py
----------------
Describes exactly which data the project uses: species, images per species per
split, and totals. With --hf it also counts the full Hugging Face dataset, to
show how much of it we use and how many images of our species sit in its
"test" split, which prepare_dataset.py does not use.

Run:
    python -m data_processing.dataset_stats --manifest local/data/manifest.csv
    python -m data_processing.dataset_stats --manifest local/data/manifest.csv --hf   # needs internet
"""

import argparse
from collections import Counter

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--hf", action="store_true", help="Also count the full Hugging Face dataset.")
    parser.add_argument("--dataset", default="RogerKoala/gen1-pokemon-images")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    table = manifest.pivot_table(index="label", columns="split", values="image_id", aggfunc="count")
    table = table.reindex(columns=["train", "val", "test"]).fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    table = table.sort_values("total", ascending=False)
    table.loc["TOTAL"] = table.sum()

    print(f"Species used: {manifest['label'].nunique()}")
    print(f"Images used: {len(manifest)} (each also has a silhouette version: "
          f"{(manifest['status'] == 'ok').sum()} silhouettes)\n")
    print(table.to_string())
    per_species = table.drop(index="TOTAL")["total"]
    print(f"\nImages per species: min {per_species.min()}, median {per_species.median():g}, "
          f"max {per_species.max()} ({per_species.idxmax()})")

    if not args.hf:
        return

    from datasets import ClassLabel, load_dataset
    from data_processing.prepare_dataset import extract_species, normalize_name

    used = {normalize_name(name) for name in manifest["label"].unique()}
    data = load_dataset(args.dataset)
    print(f"\nFull Hugging Face dataset '{args.dataset}':")
    grand_total = 0
    for split_name, split in data.items():
        label_col = "label" if "label" in split.column_names else split.column_names[-1]
        feature = split.features[label_col]
        raw = split[label_col]
        names = [feature.int2str(v) if isinstance(feature, ClassLabel) else v for v in raw]
        species = Counter(normalize_name(extract_species(n)) for n in names)
        ours = sum(count for name, count in species.items() if name in used)
        grand_total += len(split)
        print(f"  {split_name:6s} {len(split):5d} images, {len(species)} species; "
              f"{ours} images of our {len(used)} species")
    print(f"  total  {grand_total:5d} images")
    print("prepare_dataset.py uses only the 'train' split, so images of our species in other splits are unused.")


if __name__ == "__main__":
    main()
