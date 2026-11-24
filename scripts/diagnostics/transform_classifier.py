"""Isolated geometric-transform diagnostic for the existing ARC CNN encoders.

No program encoder, task GRU, or candidate GRU participates in this experiment.

Train example:
  python scripts/diagnostics/transform_classifier.py train \
      --config configs/diagnostics/transform_classifier.yaml \
      --encoder joint --device cuda

Evaluate example:
  python scripts/diagnostics/transform_classifier.py evaluate \
      --checkpoint experiments/diagnostics/transform-classifier/joint/best.pt \
      --device cuda
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import random
from pathlib import Path

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from arc_revision.models.encoder import JointCNNGridEncoder, SharedCNNGridEncoder

TRANSFORM_NAMES = (
    "identity",
    "rotate_90",
    "rotate_180",
    "reflect_horizontal",
    "reflect_vertical",
)
NUM_CLASSES = len(TRANSFORM_NAMES)
GRID_SIZE = 5


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")
    if name not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu', 'cuda', or 'auto'")
    return torch.device(name)


def make_base_grids(count: int, seed: int) -> Tensor:
    """Create distinct, random 5x5 input grids (not transformed pairs)."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    generator = torch.Generator().manual_seed(seed)
    grids = []
    seen = set()
    while len(grids) < count:
        grid = torch.randint(
            0, 10, (GRID_SIZE, GRID_SIZE), generator=generator,
            dtype=torch.long,
        )
        key = tuple(grid.reshape(-1).tolist())
        if key in seen:
            continue
        # Avoid inherently ambiguous examples, even when exceptionally rare.
        variants = transformations(grid.unsqueeze(0))[0]
        if any(
            torch.equal(variants[a], variants[b])
            for a in range(NUM_CLASSES)
            for b in range(a + 1, NUM_CLASSES)
        ):
            continue
        seen.add(key)
        grids.append(grid)
    return torch.stack(grids)


def transformations(grids: Tensor) -> Tensor:
    """Return [N, 5, H, W] using repo-compatible transform semantics."""
    if grids.ndim != 3 or tuple(grids.shape[1:]) != (GRID_SIZE, GRID_SIZE):
        raise ValueError("grids must have shape [N, 5, 5]")
    return torch.stack(
        (
            grids,
            torch.rot90(grids, k=-1, dims=(-2, -1)),
            torch.rot90(grids, k=2, dims=(-2, -1)),
            torch.flip(grids, dims=(-2,)),
            torch.flip(grids, dims=(-1,)),
        ), dim=1,
    )


def make_dataset(grids: Tensor) -> TensorDataset:
    """Every base grid receives *all* five labels, preventing input-only shortcuts.

    Splitting the base grids before calling this function avoids data leakage.
    """
    outputs = transformations(grids)
    num_grids = grids.shape[0]
    inputs = grids[:, None, :, :].expand(-1, NUM_CLASSES, -1, -1)
    pairs = torch.stack((inputs, outputs), dim=2)
    pairs = pairs.reshape(num_grids * NUM_CLASSES, 2, GRID_SIZE, GRID_SIZE)
    labels = torch.arange(NUM_CLASSES).expand(num_grids, -1).reshape(-1)
    return TensorDataset(pairs, labels)


def make_splits(config: dict) -> dict[str, TensorDataset]:
    """Make train/val/test from disjoint input grids, each with 5 classes."""
    counts = [
        config["data"]["train_grids"],
        config["data"]["validation_grids"],
        config["data"]["test_grids"],
    ]
    base_grids = make_base_grids(sum(counts), config["experiment"]["dataset_seed"])
    partitions = base_grids.split(counts)
    return {
        name: make_dataset(grids)
        for name, grids in zip(("train", "validation", "test"), partitions)
    }


class TransformClassifier(nn.Module):
    """Existing demonstration CNN followed directly by a 5-way classifier."""

    def __init__(self, encoder_type: str, embedding_dim: int = 128) -> None:
        super().__init__()
        choices = {
            "joint": JointCNNGridEncoder,
            "shared": SharedCNNGridEncoder,
        }
        if encoder_type not in choices:
            raise ValueError("encoder_type must be 'joint' or 'shared'")
        if type(embedding_dim) is not int or embedding_dim < 1:
            raise ValueError("embedding_dim must be a positive integer")
        self.encoder_type = encoder_type
        self.encoder = choices[encoder_type](embedding_dim=embedding_dim)
        self.classifier = nn.Linear(embedding_dim, NUM_CLASSES)

    def forward(self, pairs: Tensor) -> Tensor:
        if pairs.ndim != 4 or tuple(pairs.shape[1:]) != (2, GRID_SIZE, GRID_SIZE):
            raise ValueError("pairs must have shape [B, 2, 5, 5]")
        # Existing ARC encoders expect [B, T, 2, 5, 5]; here T=1.
        embedding = self.encoder(pairs.unsqueeze(1)).squeeze(1)
        return self.classifier(embedding)


def read_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping")
    return config


def validate_config(config: dict) -> None:
    try:
        exp = config["experiment"]
        data = config["data"]
        model = config["model"]
        training = config["training"]
        output_dir = config["output_dir"]
        encoder = model["encoder_type"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing config value: {exc}") from exc

    if encoder not in ("shared", "joint"):
        raise ValueError("model.encoder_type must be 'joint' or 'shared'")
    for key in ("seed", "dataset_seed"):
        if type(exp.get(key)) is not int or exp[key] < 0:
            raise ValueError(f"experiment.{key} must be a nonnegative integer")
    for key in ("train_grids", "validation_grids", "test_grids"):
        if type(data.get(key)) is not int or data[key] <= 0:
            raise ValueError(f"data.{key} must be a positive integer")
    if type(model.get("embedding_dim")) is not int or model["embedding_dim"] <= 0:
        raise ValueError("model.embedding_dim must be a positive integer")
    for key in ("epochs", "batch_size"):
        if type(training.get(key)) is not int or training[key] <= 0:
            raise ValueError(f"training.{key} must be a positive integer")
    lr = training.get("learning_rate")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("training.learning_rate must be finite and positive")
    if training.get("device") not in ("cpu", "cuda", "auto"):
        raise ValueError("training.device must be cpu, cuda, or auto")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("output_dir must be a nonempty string")


def make_loader(dataset: TensorDataset, config: dict, *, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(config["experiment"]["seed"])
    return DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def run_epoch(
    model: TransformClassifier,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    is_training = optimizer is not None
    model.train(is_training)
    loss_total = 0.0
    correct = 0
    count = 0
    with torch.set_grad_enabled(is_training):
        for pairs, labels in loader:
            pairs, labels = pairs.to(device), labels.to(device)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(pairs)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite diagnostic loss")
            if is_training:
                loss.backward()
                optimizer.step()
            loss_total += loss.item() * labels.numel()
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            count += labels.numel()
    return {"loss": loss_total / count, "accuracy": correct / count, "examples": count}


def confusion_matrix(model: TransformClassifier, loader: DataLoader, device: torch.device) -> list[list[int]]:
    counts = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        for pairs, labels in loader:
            prediction = model(pairs.to(device)).argmax(dim=-1).cpu()
            for truth, predicted in zip(labels.tolist(), prediction.tolist()):
                counts[truth, predicted] += 1
    return counts.tolist()


def train(config: dict) -> Path:
    validate_config(config)
    set_seed(config["experiment"]["seed"])
    device = select_device(config["training"]["device"])
    datasets = make_splits(config)
    train_loader = make_loader(datasets["train"], config, shuffle=True)
    # Evaluate train-set performance with *final* weights of each epoch.
    train_eval_loader = make_loader(datasets["train"], config, shuffle=False)
    val_loader = make_loader(datasets["validation"], config, shuffle=False)

    model = TransformClassifier(
        encoder_type=config["model"]["encoder_type"],
        embedding_dim=config["model"]["embedding_dim"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (output_dir / "metadata.json").write_text(
        json.dumps({
            "torch": torch.__version__,
            "python": platform.python_version(),
            "device": str(device),
            "classes": list(TRANSFORM_NAMES),
            "chance_accuracy": 1 / NUM_CLASSES,
            "chance_cross_entropy": math.log(NUM_CLASSES),
            "train_and_validation_split_by_base_input_grid": True,
        }, indent=2) + "\n", encoding="utf-8",
    )

    best_val_loss = float("inf")
    for epoch in range(1, config["training"]["epochs"] + 1):
        run_epoch(model, train_loader, device, optimizer)
        train_metrics = run_epoch(model, train_eval_loader, device)
        validation_metrics = run_epoch(model, val_loader, device)
        metrics = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(metrics) + "\n")
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": copy.deepcopy(config),
            "metrics": metrics,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if validation_metrics["loss"] < best_val_loss:
            best_val_loss = validation_metrics["loss"]
            torch.save(checkpoint, output_dir / "best.pt")
        print(
            f"Epoch {epoch}/{config['training']['epochs']} | "
            f"train_acc={train_metrics['accuracy']:.3f} "
            f"val_acc={validation_metrics['accuracy']:.3f} "
            f"val_ce={validation_metrics['loss']:.4f}",
            flush=True,
        )
    return output_dir


def evaluate(checkpoint_path: Path, device_name: str = "auto", output: Path | None = None) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    validate_config(config)
    device = select_device(device_name)
    model = TransformClassifier(
        encoder_type=config["model"]["encoder_type"],
        embedding_dim=config["model"]["embedding_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    loader = make_loader(make_splits(config)["test"], config, shuffle=False)
    stats = run_epoch(model, loader, device)
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "encoder_type": config["model"]["encoder_type"],
        "classes": list(TRANSFORM_NAMES),
        "test": stats,
        "chance_accuracy": 1 / NUM_CLASSES,
        "confusion_matrix_rows_true_columns_predicted": confusion_matrix(model, loader, device),
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    train_parser = subcommands.add_parser("train", help="Fit a CNN-only transformation classifier")
    train_parser.add_argument("--config", type=Path, required=True)
    train_parser.add_argument("--encoder", choices=("joint", "shared"))
    train_parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    train_parser.add_argument("--output-dir", type=Path)

    eval_parser = subcommands.add_parser("evaluate", help="Evaluate the saved best checkpoint")
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    eval_parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.command == "train":
        config = read_config(args.config)
        if args.encoder:
            config["model"]["encoder_type"] = args.encoder
        if args.device:
            config["training"]["device"] = args.device
        if args.output_dir:
            config["output_dir"] = str(args.output_dir)
        print(f"Architecture: {config['model']['encoder_type']}", flush=True)
        print(f"Classes: {TRANSFORM_NAMES}; chance accuracy: {100 / NUM_CLASSES:.1f}%", flush=True)
        train(config)
    else:
        report = evaluate(args.checkpoint, args.device, args.output)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
