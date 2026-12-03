"""Evaluate *training-set memorization* for the compatibility diagnostic.

Run from the repository root:
    python scripts/diagnostics/evaluate_compatibility_overfit.py \
      --checkpoint experiments/diagnostics/candidate-compatibility/overfit-64-joint/last.pt \
      --device cuda \
      --output experiments/diagnostics/candidate-compatibility/overfit-64-joint/fit_metrics.json

IMPORTANT: evaluate last.pt, not best.pt. The upstream diagnostic selects
best.pt by VALIDATION loss, which is inappropriate for this overfit check.
"""

import argparse
import json
from pathlib import Path

import torch

from candidate_compatibility import (
    DATASET_VERSION,
    CompatibilityClassifier,
    evaluate_loader,
    fingerprint,
    make_loader,
    make_splits,
    select_device,
    validate_config,
)


def evaluate_fit(checkpoint_path: Path, device: str = "auto") -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["dataset_version"] != DATASET_VERSION:
        raise ValueError("Dataset version has changed since training")

    config = checkpoint["config"]
    validate_config(config)
    datasets = make_splits(config)
    signatures = {name: fingerprint(dataset) for name, dataset in datasets.items()}
    if signatures != checkpoint["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from the saved checkpoint")

    selected_device = select_device(device)
    model = CompatibilityClassifier(**config["model"]).to(selected_device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    results = {}
    # Both sets are evaluated in eval mode AFTER all weight updates,
    # unlike train_epoch's online, pre-update accuracy.
    for split in ("train", "validation"):
        loader = make_loader(
            datasets[split],
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            seed=config["experiment"]["seed"],
        )
        results[split] = evaluate_loader(model, loader, selected_device)

    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "encoder_type": config["model"]["encoder_type"],
        "diagnostic": "memorization (same train examples as training)",
        "chance_accuracy": 0.5,
        "train": results["train"],
        "validation": results["validation"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = evaluate_fit(args.checkpoint, device=args.device)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
