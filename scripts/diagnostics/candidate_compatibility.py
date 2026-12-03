"""Isolated program–demonstration compatibility diagnostic.

Binary question: does a candidate DSL program explain an input-output pair?
Uses the repository's actual CNN and ProgramEncoder; no task/candidate GRUs.

PowerShell examples (from repository root):
  python scripts/diagnostics/candidate_compatibility.py train --config configs/diagnostics/candidate_compatibility.yaml --encoder joint --device cuda
  python scripts/diagnostics/candidate_compatibility.py evaluate --checkpoint experiments/diagnostics/candidate-compatibility/joint/best.pt --device cuda
"""

from __future__ import annotations

import argparse
import copy
import hashlib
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

from arc_revision.data.encoding import PARAM_CAPACITY, encode_hypotheses, operation_masks
from arc_revision.data.hypotheses import Hypothesis, Operation, apply_hypothesis
from arc_revision.models.encoder import JointCNNGridEncoder, SharedCNNGridEncoder
from arc_revision.models.program_encoder import ProgramEncoder

GRID_SIZE = 5
MAX_OPS = 2
FAMILIES = ("geometry", "geometry_color")
NEGATIVE_KINDS = ("geometry_conflict", "color_conflict")
DATASET_VERSION = 1

_GEOMETRY_OPERATIONS = (
    (),
    (Operation("rotate", (90,)),),
    (Operation("rotate", (180,)),),
    (Operation("rotate", (270,)),),
    (Operation("reflect_horizontal"),),
    (Operation("reflect_vertical"),),
    (Operation("reflect_main_diagonal"),),
    (Operation("reflect_anti_diagonal"),),
)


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
        raise ValueError("device must be cpu, cuda, or auto")
    return torch.device(name)


def _sample_grid(rng: random.Random, seen: set[tuple[int, ...]]) -> Tensor:
    """Give each source pair a distinct grid containing visible nonzero colors."""
    palette = [0] * 4 + list(range(1, 10))
    for _ in range(1000):
        values = tuple(rng.choice(palette) for _ in range(GRID_SIZE * GRID_SIZE))
        if values not in seen and len({v for v in values if v != 0}) >= 2:
            seen.add(values)
            return torch.tensor(values, dtype=torch.long).reshape(GRID_SIZE, GRID_SIZE)
    raise RuntimeError("Unable to sample a new input grid")


def _sample_instance(
    rng: random.Random,
    grid: Tensor,
    family_index: int,
    negative_kind: int,
) -> tuple[Hypothesis, Tensor, Tensor]:
    """One candidate with its matching and deliberately nonmatching outputs."""
    geometry = rng.randrange(len(_GEOMETRY_OPERATIONS))
    geometry_ops = _GEOMETRY_OPERATIONS[geometry]
    replacement = ()
    source = target = None
    if family_index == 1:
        visible = sorted(set(grid.reshape(-1).tolist()) - {0})
        source = rng.choice(visible)
        target = rng.choice([c for c in range(10) if c != source])
        replacement = (Operation("replace_color", (source, target)),)

    candidate = Hypothesis(geometry_ops + replacement)
    matching_output = apply_hypothesis(grid, candidate)

    if negative_kind == 1:
        # Same geometry and source color, but a conflicting replacement target.
        assert family_index == 1 and source is not None and target is not None
        other_target = rng.choice([c for c in range(10) if c not in (source, target)])
        competing = Hypothesis(
            geometry_ops + (Operation("replace_color", (source, other_target)),)
        )
        conflicting_output = apply_hypothesis(grid, competing)
    else:
        # Same color mapping, but a different spatial transformation.
        indices = [i for i in range(len(_GEOMETRY_OPERATIONS)) if i != geometry]
        rng.shuffle(indices)
        conflicting_output = None
        for other_geometry in indices:
            competing = Hypothesis(_GEOMETRY_OPERATIONS[other_geometry] + replacement)
            output = apply_hypothesis(grid, competing)
            if not torch.equal(output, matching_output):
                conflicting_output = output
                break
        if conflicting_output is None:
            raise RuntimeError("No inconsistent geometry candidate found")

    if torch.equal(matching_output, conflicting_output):
        raise AssertionError("Negative example must be semantically inconsistent")
    return candidate, matching_output, conflicting_output


def make_split(count_per_family: int, seed: int, seen: set[tuple[int, ...]]) -> TensorDataset:
    """Exactly one positive and one negative per input/candidate; both families.

    TensorDataset fields:
      pairs [N,2,5,5]; op_ids [N,2]; op_params [N,2,PARAM_CAPACITY];
      labels [N] float; family [N] long; negative_kind [N] long.
    Adjacent indices 2i and 2i+1 share input and candidate, and differ in output.
    """
    rng = random.Random(seed)
    pairs, op_ids, op_params, labels, families, kinds = [], [], [], [], [], []
    for family in range(len(FAMILIES)):
        for index in range(count_per_family):
            grid = _sample_grid(rng, seen)
            kind = 0 if family == 0 or index % 2 == 0 else 1
            candidate, matching, conflicting = _sample_instance(rng, grid, family, kind)
            encoded = encode_hypotheses((candidate,))
            ids = torch.zeros(MAX_OPS, dtype=torch.long)
            params = torch.zeros(MAX_OPS, PARAM_CAPACITY, dtype=torch.long)
            length = encoded.op_ids.shape[1]
            if length > MAX_OPS:
                raise AssertionError("Program length exceeds diagnostic capacity")
            ids[:length] = encoded.op_ids[0]
            params[:length] = encoded.op_params[0]
            for label, output in ((1.0, matching), (0.0, conflicting)):
                pairs.append(torch.stack((grid, output)))
                op_ids.append(ids)
                op_params.append(params)
                labels.append(label)
                families.append(family)
                kinds.append(kind)

    dataset = TensorDataset(
        torch.stack(pairs),
        torch.stack(op_ids),
        torch.stack(op_params),
        torch.tensor(labels, dtype=torch.float32),
        torch.tensor(families, dtype=torch.long),
        torch.tensor(kinds, dtype=torch.long),
    )
    return dataset


def make_splits(config: dict) -> dict[str, TensorDataset]:
    """Separate deterministic source grids across train/validation/test."""
    seed = config["experiment"]["dataset_seed"]
    counts = config["data"]
    seen: set[tuple[int, ...]] = set()
    return {
        name: make_split(counts[f"{name}_grids_per_family"], seed + offset, seen)
        for name, offset in (("train", 0), ("validation", 1_000_003), ("test", 2_000_003))
    }


def fingerprint(dataset: TensorDataset) -> str:
    digest = hashlib.sha256()
    digest.update(str(DATASET_VERSION).encode("ascii"))
    for tensor in dataset.tensors:
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


class CompatibilityClassifier(nn.Module):
    """Existing CNN + existing ProgramEncoder + small interaction MLP."""

    def __init__(
        self,
        encoder_type: str = "joint",
        embedding_dim: int = 128,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        choices = {"joint": JointCNNGridEncoder, "shared": SharedCNNGridEncoder}
        if encoder_type not in choices:
            raise ValueError("encoder_type must be joint or shared")
        if type(embedding_dim) is not int or embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        self.encoder_type = encoder_type
        self.demonstration_encoder = choices[encoder_type](embedding_dim=embedding_dim)
        self.program_encoder = ProgramEncoder(embedding_dim=embedding_dim)
        self.demo_norm = nn.LayerNorm(embedding_dim)
        self.program_norm = nn.LayerNorm(embedding_dim)
        self.compatibility_head = nn.Sequential(
            nn.Linear(4 * embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pairs: Tensor, op_ids: Tensor, op_params: Tensor) -> Tensor:
        if pairs.ndim != 4 or tuple(pairs.shape[1:]) != (2, GRID_SIZE, GRID_SIZE):
            raise ValueError("pairs must have shape [B, 2, 5, 5]")
        batch = pairs.shape[0]
        if op_ids.ndim != 2 or op_ids.shape != (batch, MAX_OPS):
            raise ValueError(f"op_ids must have shape [B, {MAX_OPS}]")
        if op_params.shape != (batch, MAX_OPS, PARAM_CAPACITY):
            raise ValueError("op_params have invalid shape")

        demo_vector = self.demo_norm(
            self.demonstration_encoder(pairs.unsqueeze(1)).squeeze(1)
        )
        # Each example has exactly one program (K=1), as opposed to a candidate list.
        batched_ids = op_ids.unsqueeze(1)
        batched_params = op_params.unsqueeze(1)
        op_mask, param_mask = operation_masks(batched_ids)
        program_vector = self.program_norm(
            self.program_encoder(
                batched_ids,
                batched_params,
                op_mask,
                param_mask,
                torch.ones(batch, 1, dtype=torch.bool, device=pairs.device),
            ).squeeze(1)
        )
        features = torch.cat(
            (demo_vector, program_vector, demo_vector * program_vector,
             torch.abs(demo_vector - program_vector)),
            dim=-1,
        )
        return self.compatibility_head(features).squeeze(-1)


def read_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return config


def validate_config(config: dict) -> None:
    try:
        experiment = config["experiment"]
        data = config["data"]
        model = config["model"]
        training = config["training"]
        output_dir = config["output_dir"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing required configuration section: {exc}") from exc
    for name in ("seed", "dataset_seed"):
        if type(experiment.get(name)) is not int or experiment[name] < 0:
            raise ValueError(f"experiment.{name} must be a nonnegative integer")
    for split in ("train", "validation", "test"):
        key = f"{split}_grids_per_family"
        if type(data.get(key)) is not int or data[key] < 1:
            raise ValueError(f"data.{key} must be a positive integer")
    if model.get("encoder_type") not in ("joint", "shared"):
        raise ValueError("model.encoder_type must be joint or shared")
    for key in ("embedding_dim", "hidden_dim"):
        if type(model.get(key)) is not int or model[key] < 1:
            raise ValueError(f"model.{key} must be a positive integer")
    for key in ("epochs", "batch_size"):
        if type(training.get(key)) is not int or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    lr = training.get("learning_rate")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("training.learning_rate must be positive and finite")
    if training.get("device") not in ("auto", "cpu", "cuda"):
        raise ValueError("training.device must be auto, cpu, or cuda")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("output_dir must be a nonempty string")


def make_loader(dataset: TensorDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def train_epoch(
    model: CompatibilityClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict:
    """Online training metrics; not a final-weight reevaluation of train set."""
    model.train()
    count = correct = 0
    total_loss = 0.0
    for pair, op_ids, op_params, labels, _, _ in loader:
        pair, op_ids, op_params = pair.to(device), op_ids.to(device), op_params.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(pair, op_ids, op_params)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite compatibility loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += int(((logits >= 0).float() == labels).sum().item())
        count += len(labels)
    return {"loss": total_loss / count, "accuracy": correct / count, "examples": count}


def _accuracy(scores: Tensor, labels: Tensor) -> float:
    return float(((scores >= 0).float() == labels).float().mean().item())


def _summarize(scores: Tensor, labels: Tensor, families: Tensor, kinds: Tensor) -> dict:
    """Evaluate both ordinary classification and matched-pair ranking."""
    if len(scores) == 0 or len(scores) % 2:
        raise ValueError("Evaluation requires complete positive/negative pairs")
    if not (labels[::2] == 1).all() or not (labels[1::2] == 0).all():
        raise ValueError("Evaluation dataset must preserve adjacent matched pairs")
    if not torch.equal(families[::2], families[1::2]) or not torch.equal(kinds[::2], kinds[1::2]):
        raise ValueError("Matched pairs must have identical metadata")

    def pairwise(mask: Tensor) -> float:
        pos, neg = scores[::2][mask], scores[1::2][mask]
        return float(((pos > neg).float() + 0.5 * (pos == neg).float()).mean().item())

    metrics = {
        "examples": len(scores),
        "positive_examples": int(labels.sum().item()),
        "negative_examples": int((1 - labels).sum().item()),
        "loss": float(F.binary_cross_entropy_with_logits(scores, labels).item()),
        "accuracy": _accuracy(scores, labels),
        "positive_recall": float((scores[labels == 1] >= 0).float().mean().item()),
        "negative_specificity": float((scores[labels == 0] < 0).float().mean().item()),
        "paired_ranking_accuracy": pairwise(torch.ones(len(scores) // 2, dtype=torch.bool)),
        "by_family": {},
        "by_negative_kind": {},
    }
    for family, name in enumerate(FAMILIES):
        mask = families == family
        metrics["by_family"][name] = {
            "examples": int(mask.sum().item()),
            "accuracy": _accuracy(scores[mask], labels[mask]),
            "paired_ranking_accuracy": pairwise(families[::2] == family),
            "positive_recall": float((scores[mask & (labels == 1)] >= 0).float().mean().item()),
            "negative_specificity": float((scores[mask & (labels == 0)] < 0).float().mean().item()),
        }
    for kind, name in enumerate(NEGATIVE_KINDS):
        mask = kinds == kind
        if not mask.any():
            continue
        metrics["by_negative_kind"][name] = {
            "examples": int(mask.sum().item()),
            "accuracy": _accuracy(scores[mask], labels[mask]),
            "paired_ranking_accuracy": pairwise(kinds[::2] == kind),
        }
    return metrics


def evaluate_loader(model: CompatibilityClassifier, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    outputs = [[], [], [], []]
    with torch.inference_mode():
        for pair, op_ids, op_params, labels, family, kind in loader:
            scores = model(pair.to(device), op_ids.to(device), op_params.to(device)).cpu()
            for target, tensor in zip(outputs, (scores, labels, family, kind)):
                target.append(tensor)
    return _summarize(*(torch.cat(values) for values in outputs))


def train(config: dict) -> Path:
    validate_config(config)
    set_seed(config["experiment"]["seed"])
    device = select_device(config["training"]["device"])
    datasets = make_splits(config)
    signatures = {name: fingerprint(ds) for name, ds in datasets.items()}
    train_config = config["training"]
    loaders = {
        name: make_loader(ds, train_config["batch_size"], name == "train", config["experiment"]["seed"])
        for name, ds in datasets.items()
    }
    settings = config["model"]
    model = CompatibilityClassifier(**settings).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_config["learning_rate"])
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (output_dir / "metadata.json").write_text(json.dumps({
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": signatures,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": str(device),
    }, indent=2), encoding="utf-8")

    best_loss = float("inf")
    for epoch in range(1, train_config["epochs"] + 1):
        train_metrics = train_epoch(model, loaders["train"], optimizer, device)
        val_metrics = evaluate_loader(model, loaders["validation"], device)
        metrics = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        checkpoint = {
            "epoch": epoch,
            "config": config,
            "dataset_version": DATASET_VERSION,
            "dataset_sha256": signatures,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            torch.save(checkpoint, output_dir / "best.pt")
        print(
            f"Epoch {epoch}/{train_config['epochs']} | "
            f"train_acc={train_metrics['accuracy']:.3f} "
            f"val_acc={val_metrics['accuracy']:.3f} "
            f"val_pair={val_metrics['paired_ranking_accuracy']:.3f} "
            f"val_geo={val_metrics['by_family']['geometry']['accuracy']:.3f} "
            f"val_comp={val_metrics['by_family']['geometry_color']['accuracy']:.3f}",
            flush=True,
        )
    return output_dir


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    device: str = "cpu",
    output_path: Path | str | None = None,
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["dataset_version"] != DATASET_VERSION:
        raise ValueError("Dataset generator version changed since training")
    config = checkpoint["config"]
    validate_config(config)
    datasets = make_splits(config)
    signatures = {name: fingerprint(ds) for name, ds in datasets.items()}
    if signatures != checkpoint["dataset_sha256"]:
        raise ValueError("Diagnostic dataset no longer matches training checkpoint")
    device_obj = select_device(device)
    model = CompatibilityClassifier(**config["model"]).to(device_obj)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    loader = make_loader(
        datasets["test"], config["training"]["batch_size"], False, config["experiment"]["seed"]
    )
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "encoder_type": config["model"]["encoder_type"],
        "split": "test",
        "dataset_version": DATASET_VERSION,
        "test_sha256": signatures["test"],
        "chance_accuracy": 0.5,
        "test": evaluate_loader(model, loader, device_obj),
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    train_parser = modes.add_parser("train", help="Train compatibility classifier")
    train_parser.add_argument("--config", type=Path, required=True)
    train_parser.add_argument("--encoder", choices=("joint", "shared"))
    train_parser.add_argument("--device", choices=("cuda", "cpu", "auto"))
    train_parser.add_argument("--output-dir", type=Path)
    eval_parser = modes.add_parser("evaluate", help="Evaluate best checkpoint on held-out test set")
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    eval_parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        config = copy.deepcopy(read_config(args.config))
        if args.encoder:
            config["model"]["encoder_type"] = args.encoder
        if args.device:
            config["training"]["device"] = args.device
        if args.output_dir:
            config["output_dir"] = str(args.output_dir)
        train(config)
    else:
        print(json.dumps(evaluate_checkpoint(args.checkpoint, args.device, args.output), indent=2))


if __name__ == "__main__":
    main()
