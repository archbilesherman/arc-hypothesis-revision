"""Controlled geometry-only candidate compatibility diagnostic.

Compares the same joint CNN and four-feature compatibility head with:
  - learned: the existing DSL ProgramEncoder
  - onehot: an explicit, fixed 8-class geometry identity vector

Reuses the original candidate compatibility generator, matched-pair metrics,
and disjoint train/validation/test source grids. No source files are replaced.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
from pathlib import Path

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

# Works both as a file invoked from PowerShell and as a module in pytest.
try:
    from . import candidate_compatibility as base
except ImportError:
    import candidate_compatibility as base

from arc_revision.data.encoding import OP_KINDS, PARAM_CAPACITY

OP_IDS = {name: i + 1 for i, name in enumerate(OP_KINDS)}

DIAGNOSTIC_VERSION = 1
NUM_GEOMETRIES = 8


def geometry_ids(op_ids: Tensor, op_params: Tensor) -> Tensor:
    """Decode the eight D4 geometry classes from the existing DSL tokenization.

    Class order matches candidate_compatibility._GEOMETRY_OPERATIONS:
      identity, rotate90, rotate180, rotate270,
      horizontal, vertical, main diagonal, anti diagonal.
    Geometry-only programs must be empty or contain exactly one operation.
    """
    if op_ids.ndim != 2 or op_ids.shape[1] != base.MAX_OPS:
        raise ValueError(f"Expected op_ids [B, {base.MAX_OPS}]")
    if op_ids.dtype != torch.long:
        raise TypeError("op_ids must be torch.long")
    if op_params.shape != (op_ids.shape[0], base.MAX_OPS, PARAM_CAPACITY):
        raise ValueError("Invalid op_params shape")
    if op_params.dtype != torch.long:
        raise TypeError("op_params must be torch.long")
    if (op_ids[:, 1:] != 0).any():
        raise ValueError("One-hot diagnostic only accepts geometry-only programs")

    first = op_ids[:, 0]
    indices = torch.zeros_like(first)
    rotate = first == OP_IDS["rotate"]
    if rotate.any():
        quarter_turns = op_params[rotate, 0, 0]
        if ((quarter_turns < 1) | (quarter_turns > 3)).any():
            raise ValueError("Rotation quarter turns must be 1, 2, or 3")
        indices[rotate] = quarter_turns

    reflect_kinds = (
        "reflect_horizontal", "reflect_vertical",
        "reflect_main_diagonal", "reflect_anti_diagonal",
    )
    for index, name in enumerate(reflect_kinds, start=4):
        indices[first == OP_IDS[name]] = index

    supported = first == 0
    supported |= rotate
    for name in reflect_kinds:
        supported |= first == OP_IDS[name]
    if not supported.all():
        raise ValueError("One-hot diagnostic only accepts geometry-only programs")
    return indices


class GeometryOneHotCompatibilityClassifier(base.CompatibilityClassifier):
    """Same joint CNN and scoring head; replace ProgramEncoder with fixed one-hot."""

    def __init__(
        self, encoder_type: str = "joint", embedding_dim: int = 128,
        hidden_dim: int = 128,
    ) -> None:
        if embedding_dim < NUM_GEOMETRIES:
            raise ValueError("embedding_dim must be at least 8 for fixed one-hot")
        super().__init__(
            encoder_type=encoder_type, embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
        )
        del self.program_encoder
        # Keep exactly the same feature/head dimensions as the learned control.
        # No learned program-side embedding or normalization parameters.
        self.program_norm = nn.LayerNorm(embedding_dim, elementwise_affine=False)
        self.embedding_dim = embedding_dim

    def forward(self, pairs: Tensor, op_ids: Tensor, op_params: Tensor) -> Tensor:
        if pairs.ndim != 4 or tuple(pairs.shape[1:]) != (
            2, base.GRID_SIZE, base.GRID_SIZE
        ):
            raise ValueError("pairs must have shape [B, 2, 5, 5]")
        if op_ids.shape[0] != pairs.shape[0]:
            raise ValueError("Program and demonstration batch sizes differ")

        indices = geometry_ids(op_ids, op_params)
        demo_vector = self.demo_norm(
            self.demonstration_encoder(pairs.unsqueeze(1)).squeeze(1)
        )
        # The first eight components identify the exact geometry; remaining
        # components are fixed zeros. F.pad changes neither identity nor rank.
        fixed_onehot = F.one_hot(indices, num_classes=NUM_GEOMETRIES).to(
            dtype=demo_vector.dtype
        )
        program_vector = F.pad(
            fixed_onehot, (0, self.embedding_dim - NUM_GEOMETRIES)
        )
        program_vector = self.program_norm(program_vector)
        features = torch.cat(
            (
                demo_vector,
                program_vector,
                demo_vector * program_vector,
                torch.abs(demo_vector - program_vector),
            ),
            dim=-1,
        )
        return self.compatibility_head(features).squeeze(-1)


def geometry_only(dataset: TensorDataset) -> TensorDataset:
    """Select geometry examples, preserving adjacent matched +/- pairs."""
    keep = dataset.tensors[4] == 0  # family == geometry
    result = TensorDataset(*(tensor[keep] for tensor in dataset.tensors))
    labels = result.tensors[3]
    if len(labels) == 0 or len(labels) % 2:
        raise ValueError("Geometry-only split must contain matched pairs")
    if not (labels[::2] == 1).all() or not (labels[1::2] == 0).all():
        raise ValueError("Geometry-only split broke positive/negative pairing")
    return result


def make_geometry_splits(config: dict) -> dict[str, TensorDataset]:
    # This uses exactly the same deterministic source grids and candidates
    # as the original candidate-compatibility experiment, filtered to geometry.
    return {
        name: geometry_only(ds)
        for name, ds in base.make_splits(config).items()
    }


def validate_config(config: dict) -> None:
    base.validate_config(config)
    if config["model"]["encoder_type"] != "joint":
        raise ValueError("Use encoder_type=joint for this controlled comparison")
    if config["model"]["embedding_dim"] < NUM_GEOMETRIES:
        raise ValueError("embedding_dim must be >= 8")
    if config["diagnostic"]["representation"] not in ("onehot", "learned"):
        raise ValueError("diagnostic.representation must be onehot or learned")


def build_model(config: dict) -> nn.Module:
    model_kwargs = config["model"]
    if config["diagnostic"]["representation"] == "onehot":
        return GeometryOneHotCompatibilityClassifier(**model_kwargs)
    return base.CompatibilityClassifier(**model_kwargs)


def _loaders(
    config: dict, splits: dict[str, TensorDataset], *, shuffle_train: bool = True
):
    return {
        name: base.make_loader(
            ds, config["training"]["batch_size"],
            name == "train" and shuffle_train, config["experiment"]["seed"],
        )
        for name, ds in splits.items()
    }



def evaluate_loader(model: nn.Module, loader, device: torch.device) -> dict:
    """Geometry-only metrics, including paired rankings and per-class breakdown."""
    model.eval()
    scores_all, labels_all, ids_all, params_all, kinds_all = [], [], [], [], []
    with torch.inference_mode():
        for pairs, ids, params, labels, families, kinds in loader:
            if not (families == 0).all():
                raise ValueError("Non-geometry example entered diagnostic")
            scores_all.append(model(pairs.to(device), ids.to(device), params.to(device)).cpu())
            labels_all.append(labels)
            ids_all.append(ids)
            params_all.append(params)
            kinds_all.append(kinds)

    scores = torch.cat(scores_all)
    labels = torch.cat(labels_all)
    op_ids = torch.cat(ids_all)
    op_params = torch.cat(params_all)
    kinds = torch.cat(kinds_all)
    geometries = geometry_ids(op_ids, op_params)
    if len(scores) == 0 or len(scores) % 2:
        raise ValueError("Expected nonempty paired data")
    if not (labels[::2] == 1).all() or not (labels[1::2] == 0).all():
        raise ValueError("Paired labels must alternate positive/negative")
    if not torch.equal(geometries[::2], geometries[1::2]):
        raise ValueError("Paired candidate geometry differs")
    if not torch.equal(kinds[::2], kinds[1::2]):
        raise ValueError("Paired negative-kind labels differ")

    rank = (scores[::2] > scores[1::2]).float() + 0.5 * (
        scores[::2] == scores[1::2]
    ).float()
    accuracy = ((scores >= 0).float() == labels).float()
    names = (
        "identity", "rotate_90", "rotate_180", "rotate_270",
        "reflect_horizontal", "reflect_vertical",
        "reflect_main_diagonal", "reflect_anti_diagonal",
    )
    by_geometry = {}
    for g, name in enumerate(names):
        mask = geometries == g
        if not mask.any():
            continue
        by_geometry[name] = {
            "examples": int(mask.sum().item()),
            "accuracy": float(accuracy[mask].mean().item()),
            "paired_ranking_accuracy": float(rank[geometries[::2] == g].mean().item()),
        }

    return {
        "examples": len(scores),
        "positive_examples": int((labels == 1).sum().item()),
        "negative_examples": int((labels == 0).sum().item()),
        "loss": float(F.binary_cross_entropy_with_logits(scores, labels).item()),
        "accuracy": float(accuracy.mean().item()),
        "positive_recall": float((scores[labels == 1] >= 0).float().mean().item()),
        "negative_specificity": float((scores[labels == 0] < 0).float().mean().item()),
        "paired_ranking_accuracy": float(rank.mean().item()),
        "by_geometry": by_geometry,
    }


def train(config: dict) -> Path:
    validate_config(config)
    base.set_seed(config["experiment"]["seed"])
    device = base.select_device(config["training"]["device"])
    splits = make_geometry_splits(config)
    signatures = {name: base.fingerprint(ds) for name, ds in splits.items()}
    loaders = _loaders(config, splits)
    model = build_model(config).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (output_dir / "metadata.json").write_text(json.dumps({
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "dataset_sha256": signatures,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "device": str(device),
    }, indent=2), encoding="utf-8")
    best_val_loss = math.inf
    for epoch in range(1, config["training"]["epochs"] + 1):
        online_train = base.train_epoch(model, loaders["train"], opt, device)
        validation = evaluate_loader(model, loaders["validation"], device)
        row = {"epoch": epoch, "train": online_train, "validation": validation}
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        checkpoint = {
            "epoch": epoch,
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "dataset_sha256": signatures,
            "config": config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if validation["loss"] < best_val_loss:
            best_val_loss = validation["loss"]
            torch.save(checkpoint, output_dir / "best.pt")
        print(
            f"Epoch {epoch}/{config['training']['epochs']} "
            f"| train_acc={online_train['accuracy']:.3f} "
            f"val_acc={validation['accuracy']:.3f} "
            f"val_pair={validation['paired_ranking_accuracy']:.3f}",
            flush=True,
        )
    return output_dir


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *, device: str = "auto", output_path: str | Path | None = None,
) -> dict:
    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["diagnostic_version"] != DIAGNOSTIC_VERSION:
        raise ValueError("Diagnostic version mismatch")
    config = checkpoint["config"]
    validate_config(config)
    splits = make_geometry_splits(config)
    signatures = {name: base.fingerprint(ds) for name, ds in splits.items()}
    if signatures != checkpoint["dataset_sha256"]:
        raise ValueError("Dataset fingerprint mismatch")
    device_obj = base.select_device(device)
    model = build_model(config).to(device_obj)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    loaders = _loaders(config, splits, shuffle_train=False)
    report = {
        "checkpoint": str(path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "representation": config["diagnostic"]["representation"],
        "encoder_type": config["model"]["encoder_type"],
        "chance_accuracy": 0.5,
        "geometry_classes": [
            "identity", "rotate_90", "rotate_180", "rotate_270",
            "reflect_horizontal", "reflect_vertical",
            "reflect_main_diagonal", "reflect_anti_diagonal",
        ],
        "split_sha256": signatures,
        "train": evaluate_loader(model, loaders["train"], device_obj),
        "validation": evaluate_loader(model, loaders["validation"], device_obj),
        "test": evaluate_loader(model, loaders["test"], device_obj),
    }
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    tr = modes.add_parser("train")
    tr.add_argument("--config", type=Path, required=True)
    tr.add_argument("--representation", choices=("onehot", "learned"))
    tr.add_argument("--device", choices=("cuda", "cpu", "auto"))
    tr.add_argument("--output-dir", type=Path)
    ev = modes.add_parser("evaluate")
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    ev.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        config = copy.deepcopy(base.read_config(args.config))
        if args.representation is not None:
            config["diagnostic"]["representation"] = args.representation
        if args.device is not None:
            config["training"]["device"] = args.device
        if args.output_dir is not None:
            config["output_dir"] = str(args.output_dir)
        train(config)
    else:
        print(json.dumps(
            evaluate_checkpoint(args.checkpoint, device=args.device, output_path=args.output),
            indent=2,
        ))


if __name__ == "__main__":
    main()
