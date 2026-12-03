"""Controlled relational compatibility diagnostic using v1 compatibility data.

Requires the earlier scripts/diagnostics/candidate_compatibility.py unchanged.
Train/evaluate data splits, seeds, target labels, and metrics are identical
for old MLP and new relational attention; only the neural model changes.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
from pathlib import Path

import torch
import yaml

from arc_revision.models.compatibility import (
    CrossGridCompatibilityClassifier,
    FactorizedCompatibilityClassifier,
    RelationalCompatibilityClassifier,
)

try:
    from scripts.diagnostics import candidate_compatibility as base
except ModuleNotFoundError:
    import candidate_compatibility as base


def build_model(config: dict) -> torch.nn.Module:
    settings = dict(config["model"])

    compatibility_type = settings.pop(
        "compatibility_type",
        "relational_attention",
    )

    classifiers = {
        "relational_attention": RelationalCompatibilityClassifier,
        "cross_grid": CrossGridCompatibilityClassifier,
        "factorized": FactorizedCompatibilityClassifier,
    }

    if compatibility_type not in classifiers:
        raise ValueError(
            f"Unsupported compatibility type: {compatibility_type}"
        )

    return classifiers[compatibility_type](
        **settings
    )

def validate(config: dict) -> None:
    base.validate_config(config)
    settings = config["model"]
    if settings["encoder_type"] != "joint":
        raise ValueError("relational diagnostic requires encoder_type=joint")
    for name in ("relational_dim", "attention_dim", "attention_heads"):
        value = settings.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"model.{name} must be a positive integer")
    if settings["attention_dim"] % settings["attention_heads"]:
        raise ValueError("attention_dim must be divisible by attention_heads")


def train(config: dict) -> Path:
    validate(config)
    base.set_seed(config["experiment"]["seed"])
    device = base.select_device(config["training"]["device"])
    datasets = base.make_splits(config)
    hashes = {name: base.fingerprint(ds) for name, ds in datasets.items()}
    settings = config["training"]
    loader_train = base.make_loader(datasets["train"], settings["batch_size"], True, config["experiment"]["seed"])
    loader_val = base.make_loader(datasets["validation"], settings["batch_size"], False, config["experiment"]["seed"])
    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (output / "metadata.json").write_text(json.dumps({
        "dataset_version": base.DATASET_VERSION,
        "dataset_sha256": hashes,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": str(device),
    }, indent=2), encoding="utf-8")
    best_loss = float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        train_stats = base.train_epoch(model, loader_train, optimizer, device)
        val_stats = base.evaluate_loader(model, loader_val, device)
        record = {"epoch": epoch, "train": train_stats, "validation": val_stats}
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        checkpoint = {
            "epoch": epoch, "config": config,
            "dataset_version": base.DATASET_VERSION,
            "dataset_sha256": hashes,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": record,
        }
        torch.save(checkpoint, output / "last.pt")
        if val_stats["loss"] < best_loss:
            best_loss = val_stats["loss"]
            torch.save(checkpoint, output / "best.pt")
        print(
            f"Epoch {epoch}/{settings['epochs']} | "
            f"train_acc={train_stats['accuracy']:.3f} "
            f"val_acc={val_stats['accuracy']:.3f} "
            f"val_pair={val_stats['paired_ranking_accuracy']:.3f} "
            f"val_geo={val_stats['by_family']['geometry']['accuracy']:.3f} "
            f"val_comp={val_stats['by_family']['geometry_color']['accuracy']:.3f}",
            flush=True,
        )
    return output


def evaluate(checkpoint_path: Path, device: str, output_path: Path | None = None) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    validate(config)
    if checkpoint["dataset_version"] != base.DATASET_VERSION:
        raise ValueError("Dataset version differs from checkpoint")
    datasets = base.make_splits(config)
    hashes = {name: base.fingerprint(ds) for name, ds in datasets.items()}
    if hashes != checkpoint["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from checkpoint")
    target_device = base.select_device(device)
    model = build_model(config).to(target_device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "encoder_type": "joint",
        "compatibility_type": config["model"].get(
            "compatibility_type",
            "relational_attention",
        ),
        "dataset_version": base.DATASET_VERSION,
        "chance_accuracy": 0.5,
        "split_sha256": hashes,
        "train": base.evaluate_loader(
            model, base.make_loader(datasets["train"], config["training"]["batch_size"], False, config["experiment"]["seed"]), target_device
        ),
        "validation": base.evaluate_loader(
            model, base.make_loader(datasets["validation"], config["training"]["batch_size"], False, config["experiment"]["seed"]), target_device
        ),
        "test": base.evaluate_loader(
            model, base.make_loader(datasets["test"], config["training"]["batch_size"], False, config["experiment"]["seed"]), target_device
        ),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    train_p = modes.add_parser("train")
    train_p.add_argument("--config", type=Path, required=True)
    train_p.add_argument("--device", choices=("cpu", "cuda", "auto"))
    train_p.add_argument("--output-dir", type=Path)
    eval_p = modes.add_parser("evaluate")
    eval_p.add_argument("--checkpoint", type=Path, required=True)
    eval_p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    eval_p.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        config = copy.deepcopy(base.read_config(args.config))
        if args.device:
            config["training"]["device"] = args.device
        if args.output_dir:
            config["output_dir"] = str(args.output_dir)
        train(config)
    else:
        print(json.dumps(evaluate(args.checkpoint, args.device, args.output), indent=2))


if __name__ == "__main__":
    main()
