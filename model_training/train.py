import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from evaluation.metrics import (
    compute_metrics,
    plot_experiment_comparison,
    save_confusion_matrix,
    save_results_json,
)
from model_training.dataset import PokemonImageDataset
from model_training.models import build_model


EXPERIMENTS = {
    "original_to_original": {"train": "original", "val": "original", "test": "original"},
    "original_to_silhouette": {"train": "original", "val": "original", "test": "silhouette"},
    "silhouette_to_silhouette": {"train": "silhouette", "val": "silhouette", "test": "silhouette"},
}

AUGMENTATION_EXPERIMENTS = {
    "no_augmentation": [],
    "gaussian_blur": ["gaussian_blur"],
    "random_erasing": ["random_erasing"],
    "horizontal_flip": ["horizontal_flip"],
    "blur_and_erasing": ["gaussian_blur", "random_erasing"],
    "blur_and_flip": ["gaussian_blur", "horizontal_flip"],
    "erasing_and_flip": ["random_erasing", "horizontal_flip"],
    "all_augmentations": ["gaussian_blur", "random_erasing", "horizontal_flip"],
}


# Strength settings for each augmentation. The defaults reproduce the original
# hard-coded values. They can be changed from the command line (see main) and
# are tuned in stage 1b of experiments/run_grid.py.
DEFAULT_AUG_PARAMS = {
    "blur_kernel": 3,        # Gaussian blur window size (odd). Bigger allows stronger blur.
    "blur_sigma_max": 2.0,   # blur strength is drawn uniformly from [0.1, blur_sigma_max]
    "blur_p": 0.5,           # chance that an image is blurred
    "erasing_scale_max": 0.2,  # erased patch covers 2% to this fraction of the image
    "erasing_p": 0.5,        # chance that a patch is erased
    "flip_p": 0.5,           # chance that an image is mirrored left-right
}


def make_transforms(image_size: int, augmentations: Optional[List[str]] = None,
                    aug_params: Optional[Dict[str, float]] = None):
    params = dict(DEFAULT_AUG_PARAMS, **(aug_params or {}))
    pipeline = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    augmentation_transforms = {
        "gaussian_blur": transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=int(params["blur_kernel"]),
                                     sigma=(0.1, params["blur_sigma_max"]))],
            p=params["blur_p"],
        ),
        # Runs after Normalize, so value=0 fills the patch with the average
        # (ImageNet) colour, a medium grey, not black.
        "random_erasing": transforms.RandomErasing(
            p=params["erasing_p"],
            scale=(0.02, params["erasing_scale_max"]),
            ratio=(0.3, 3.3),
            value=0,
        ),
        "horizontal_flip": transforms.RandomHorizontalFlip(p=params["flip_p"]),
    }

    for augmentation in augmentations or []:
        pipeline.append(augmentation_transforms[augmentation])

    return transforms.Compose(pipeline)


def seed_experiment(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for inputs, labels, _ in tqdm(loader, desc="Train", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)
        running_loss += loss.item() * inputs.size(0)
        running_correct += (predictions == labels).sum().item()
        running_total += labels.size(0)

    return running_loss / running_total, running_correct / running_total


def evaluate(model, loader, criterion, device) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    y_true: List[int] = []
    y_pred: List[int] = []

    with torch.no_grad():
        for inputs, labels, _ in tqdm(loader, desc="Eval", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            running_loss += loss.item() * inputs.size(0)
            running_correct += (predictions == labels).sum().item()
            running_total += labels.size(0)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    return running_loss / running_total, running_correct / running_total, y_true, y_pred


def make_loader(
    manifest_path,
    data_root,
    split,
    mode,
    transform,
    batch_size,
    shuffle,
    seed,
) -> DataLoader:
    dataset = PokemonImageDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        split=split,
        image_mode=mode,
        transform=transform,
        require_pairs=True,
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def run_experiment(
    experiment_name: str,
    experiment_modes: Dict[str, str],
    manifest_path: str,
    data_root: str,
    output_dir: Path,
    model_type: str,
    num_classes: int,
    label_names: List[str],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    image_size: int,
    device: torch.device,
    augmentations: Optional[List[str]] = None,
    seed: int = 42,
    weight_decay: float = 0.0,
    extra_test_mode: Optional[str] = None,
    save_artifacts: bool = True,
    aug_params: Optional[Dict[str, float]] = None,
):
    seed_experiment(seed)

    train_loader = make_loader(
        manifest_path,
        data_root,
        "train",
        experiment_modes["train"],
        make_transforms(image_size, augmentations, aug_params),
        batch_size,
        True,
        seed,
    )
    val_loader = make_loader(
        manifest_path,
        data_root,
        "val",
        experiment_modes["val"],
        make_transforms(image_size),
        batch_size,
        False,
        seed,
    )
    test_loader = make_loader(
        manifest_path,
        data_root,
        "test",
        experiment_modes["test"],
        make_transforms(image_size),
        batch_size,
        False,
        seed,
    )

    model = build_model(model_type=model_type, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[{experiment_name}] epoch {epoch}/{epochs} | "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    _, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    metrics = compute_metrics(y_true, y_pred)
    metrics["test_accuracy_from_loop"] = test_acc
    # Validation scores of the chosen epoch, used to pick hyperparameters.
    # The test set is never used for any choice.
    metrics["best_val_accuracy"] = best_val_acc
    metrics["best_val_loss"] = best_val_loss
    metrics["best_epoch"] = best_epoch

    experiment_dir = output_dir / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # Optionally score the same trained model on a second test set
    # (e.g. silhouettes for a colour-trained model) without retraining it.
    if extra_test_mode is not None and extra_test_mode != experiment_modes["test"]:
        extra_loader = make_loader(
            manifest_path,
            data_root,
            "test",
            extra_test_mode,
            make_transforms(image_size),
            batch_size,
            False,
            seed,
        )
        _, _, extra_true, extra_pred = evaluate(model, extra_loader, criterion, device)
        for name, value in compute_metrics(extra_true, extra_pred).items():
            metrics[f"{extra_test_mode}_test_{name}"] = value
        if save_artifacts:
            save_confusion_matrix(
                y_true=extra_true,
                y_pred=extra_pred,
                label_names=label_names,
                output_path=experiment_dir / f"confusion_matrix_{extra_test_mode}_test.png",
                title=f"{model_type} - {experiment_name} ({extra_test_mode} test)",
            )

    if save_artifacts:
        torch.save(model.state_dict(), experiment_dir / f"{model_type}_weights.pt")
        save_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            label_names=label_names,
            output_path=experiment_dir / "confusion_matrix.png",
            title=f"{model_type} - {experiment_name}",
        )

    save_results_json(
        {
            "experiment": experiment_name,
            "model_type": model_type,
            "modes": experiment_modes,
            "augmentations": augmentations or [],
            "augmentation_params": dict(DEFAULT_AUG_PARAMS, **(aug_params or {})),
            "hyperparameters": {
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "weight_decay": weight_decay,
                "epochs": epochs,
                "image_size": image_size,
                "seed": seed,
            },
            "history": history,
            "metrics": metrics,
        },
        experiment_dir / "results.json",
    )

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Pokémon classifiers across image-domain experiments.")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model", default="cnn", choices=["cnn", "mobilenetv2"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["augmentations", "domain"], default="augmentations")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--domain",
        default="original_to_original",
        choices=list(EXPERIMENTS.keys()),
        help="Image types for --mode augmentations (which images to train and test on).",
    )
    parser.add_argument(
        "--extra-test-images",
        default=None,
        choices=["original", "silhouette"],
        help="Also score the trained model on this test-image type.",
    )
    # Augmentation strengths (defaults = DEFAULT_AUG_PARAMS).
    parser.add_argument("--blur-kernel", type=int, default=DEFAULT_AUG_PARAMS["blur_kernel"])
    parser.add_argument("--blur-sigma-max", type=float, default=DEFAULT_AUG_PARAMS["blur_sigma_max"])
    parser.add_argument("--blur-p", type=float, default=DEFAULT_AUG_PARAMS["blur_p"])
    parser.add_argument("--erasing-scale-max", type=float, default=DEFAULT_AUG_PARAMS["erasing_scale_max"])
    parser.add_argument("--erasing-p", type=float, default=DEFAULT_AUG_PARAMS["erasing_p"])
    parser.add_argument("--flip-p", type=float, default=DEFAULT_AUG_PARAMS["flip_p"])
    parser.add_argument(
        "--no-artifacts",
        action="store_true",
        help="Skip saving weights and confusion matrices (faster, less disk for sweeps).",
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(EXPERIMENTS),
        choices=list(EXPERIMENTS.keys()),
    )
    parser.add_argument(
        "--augmentation-experiments",
        nargs="+",
        default=list(AUGMENTATION_EXPERIMENTS),
        choices=list(AUGMENTATION_EXPERIMENTS.keys()),
    )
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    valid_manifest = manifest[manifest["status"] == "ok"].copy()
    label_table = valid_manifest[["label_idx", "label"]].drop_duplicates().sort_values("label_idx")
    label_names = label_table["label"].tolist()
    num_classes = len(label_names)

    if num_classes < 2:
        raise ValueError("Need at least two classes to train a classifier.")

    output_dir = Path(args.output_dir) / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Training on device: {device}")

    summary: Dict[str, Dict[str, float]] = {}

    if args.mode == "augmentations":
        selected_experiments = [
            (
                experiment_name,
                EXPERIMENTS[args.domain],
                AUGMENTATION_EXPERIMENTS[experiment_name],
            )
            for experiment_name in args.augmentation_experiments
        ]
    else:
        selected_experiments = [
            (experiment_name, EXPERIMENTS[experiment_name], [])
            for experiment_name in args.experiments
        ]

    for experiment_name, experiment_modes, augmentations in selected_experiments:
        metrics = run_experiment(
            experiment_name=experiment_name,
            experiment_modes=experiment_modes,
            manifest_path=args.manifest,
            data_root=args.data_root,
            output_dir=output_dir,
            model_type=args.model,
            num_classes=num_classes,
            label_names=label_names,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            image_size=args.image_size,
            device=device,
            augmentations=augmentations,
            seed=args.seed,
            weight_decay=args.weight_decay,
            extra_test_mode=args.extra_test_images,
            save_artifacts=not args.no_artifacts,
            aug_params={key: getattr(args, key) for key in DEFAULT_AUG_PARAMS},
        )
        summary[experiment_name] = metrics

    save_results_json(summary, output_dir / "summary_metrics.json")
    plot_experiment_comparison(summary, output_dir / "experiment_comparison.png")

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2)

    print("Saved outputs to", output_dir)


if __name__ == "__main__":
    main()
