"""Evaluate belief revision under controlled inference interventions."""

import argparse
import json
from pathlib import Path

import torch

from arc_revision.data.dataset import (
    ARCEpisodeDataset,
    make_dataloader,
)
from arc_revision.evaluation.metrics import (
    belief_metrics,
    final_candidate_indices,
)
from arc_revision.models.recurrent import (
    SequentialGRUHypothesisClassifier,
)
from scripts.evaluate import (
    forward_batch,
    select_device,
)


def load_checkpoint(path, device):
    """Load a model without changing its trained parameters."""
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint["config"]
    options = config["model"]

    model = SequentialGRUHypothesisClassifier(
        demonstration_dim=options["demonstration_dim"],
        hidden_dim=options["hidden_dim"],
        program_dim=options["program_dim"],
        num_gru_layers=options["gru_layers"],
        scoring_head=options.get(
            "scoring_head", "dot_product"
        ),
        encoder_type=options.get("encoder_type", "shared"),
        compatibility_type=options.get(
            "compatibility_type", "none"
        ),
        evidence_mode=options.get("evidence_mode", "full"),
        belief_mode=options.get("belief_mode", "persistent"),
        relational_dim=options.get(
            "relational_dim", 64
        ),
        attention_dim=options.get(
            "attention_dim", 64
        ),
        attention_heads=options.get(
            "attention_heads", 4
        ),
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


def mask_tensor(
    tensor,
    rate,
    generator,
    whole_vector=False,
):
    """Remove features without rescaling retained values.

    For candidate-specific evidence, share the mask across
    candidates to avoid selectively favoring a hypothesis.
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError("Masking rate must be in [0, 1]")

    if rate == 0:
        return tensor

    if rate == 1:
        return torch.zeros_like(tensor)

    shape = list(tensor.shape)

    # [B, T, K, D] candidate-specific evidence.
    if tensor.ndim == 4:
        shape[2] = 1

    if whole_vector:
        shape[-1] = 1

    keep = torch.rand(
        shape,
        generator=generator,
        device="cpu",
    ) >= rate

    return tensor.masked_fill(
        ~keep.to(tensor.device),
        0.0,
    )


def make_mask_hook(
    rate,
    generator,
    whole_vector,
):
    """Construct an inference-only feature intervention."""

    def hook(module, inputs, output):
        return mask_tensor(
            output,
            rate,
            generator,
            whole_vector,
        )

    return hook


def pad_steps(tensor, steps=5):
    """Pad the time axis for aggregation across batches."""
    if tensor.shape[1] > steps:
        raise ValueError("Unexpected sequence length")

    padding = tensor.new_zeros(
        tensor.shape[0],
        steps - tensor.shape[1],
    )

    return torch.cat(
        (tensor, padding),
        dim=1,
    )


def summarize_metric(values, eligible):
    """Return the mean and number of eligible observations."""
    selected = values[eligible]

    count = selected.numel()

    return {
        "mean": (
            float(selected.double().mean())
            if count else None
        ),
        "count": count,
    }


def summarize_group(
    group,
    correct,
    observations,
):
    """Summarize one episode subset."""
    selected_correct = correct[group]

    result = {
        "examples": int(group.sum()),
        "program_accuracy": (
            float(selected_correct.double().mean())
            if selected_correct.numel() else None
        ),
        "belief_metrics": {},
        "by_step": {},
    }

    for name, (values, eligible) in observations.items():
        result["belief_metrics"][name] = summarize_metric(
            values[group],
            eligible[group],
        )

    for step in range(5):
        result["by_step"][str(step + 1)] = {
            name: summarize_metric(
                values[group, step],
                eligible[group, step],
            )
            for name, (values, eligible)
            in observations.items()
        }

    return result


@torch.inference_mode()
def evaluate_condition(
    model,
    loader,
    device,
    condition="clean",
    rate=0.0,
    seed=42,
):
    """Evaluate one intervention on the fixed test dataset."""

    allowed = {
        "clean",
        "reset_task",
        "reset_candidate",
        "reset_both",
        "demo_features",
        "demo_vectors",
        "evidence_features",
        "evidence_vectors",
    }

    if condition not in allowed:
        raise ValueError(f"Unknown condition: {condition}")

    if model.scoring_head != "candidate_gru":
        raise ValueError("Expected candidate GRU model")

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    handles = []

    old_task_reset = model.reset_task_state
    old_candidate_reset = (
        model.belief_head.reset_each_step
    )

    model.reset_task_state = condition in (
        "reset_task",
        "reset_both",
    )

    model.belief_head.reset_each_step = condition in (
        "reset_candidate",
        "reset_both",
    )

    correct_batches = []
    ambiguity_batches = []
    length_batches = []

    accumulated = {}

    try:
        if condition in (
            "demo_features",
            "demo_vectors",
        ):
            handles.append(
                model.demonstration_encoder
                .register_forward_hook(
                    make_mask_hook(
                        rate,
                        generator,
                        whole_vector=(
                            condition == "demo_vectors"
                        ),
                    )
                )
            )

        elif condition in (
            "evidence_features",
            "evidence_vectors",
        ):
            if model.compatibility_type != "factorized":
                raise ValueError(
                    "Structured masking requires "
                    "factorized evidence"
                )

            handles.append(
                model.alternative_evidence
                .register_forward_hook(
                    make_mask_hook(
                        rate,
                        generator,
                        whole_vector=(
                            condition == "evidence_vectors"
                        ),
                    )
                )
            )

        for batch in loader:
            batch = batch.to(device)

            logits = forward_batch(
                model,
                batch,
            )

            predicted = final_candidate_indices(
                logits,
                batch.demo_mask,
                batch.candidate_mask,
            )

            correct_batches.append(
                (
                    predicted == batch.rule_index
                ).cpu()
            )

            ambiguity_batches.append(
                (
                    batch.valid_masks[:, 0].sum(dim=-1)
                    > 1
                ).cpu()
            )

            length_batches.append(
                batch.demo_mask.sum(dim=-1).cpu()
            )

            observations = belief_metrics(
                logits,
                batch.soft_targets,
                batch.valid_masks,
                batch.demo_mask,
                batch.candidate_mask,
            )

            for name, (values, eligible) in observations.items():
                if name not in accumulated:
                    accumulated[name] = ([], [])

                accumulated[name][0].append(
                    pad_steps(values.cpu())
                )

                accumulated[name][1].append(
                    pad_steps(eligible.cpu())
                )

    finally:
        # Never leave an intervention active for subsequent
        # evaluations or normal model inference.
        for handle in handles:
            handle.remove()

        model.reset_task_state = old_task_reset

        model.belief_head.reset_each_step = (
            old_candidate_reset
        )

    correct = torch.cat(correct_batches)
    ambiguous = torch.cat(ambiguity_batches)
    lengths = torch.cat(length_batches)

    observations = {
        name: (
            torch.cat(values),
            torch.cat(eligible),
        )
        for name, (values, eligible)
        in accumulated.items()
    }

    return {
        "condition": condition,
        "mask_rate": rate,
        "seed": seed,
        "overall": summarize_group(
            torch.ones_like(correct),
            correct,
            observations,
        ),
        "by_ambiguity": {
            "ambiguous": summarize_group(
                ambiguous,
                correct,
                observations,
            ),
            "unambiguous": summarize_group(
                ~ambiguous,
                correct,
                observations,
            ),
        },
        "by_num_demos": {
            str(length): summarize_group(
                lengths == length,
                correct,
                observations,
            )
            for length in range(2, 6)
        },
    }


def build_conditions(
    model,
    suite,
    rates,
    seeds,
):
    """Generate the requested experimental conditions."""

    conditions = [
        ("clean", 0.0, seeds[0]),
    ]

    if (suite in ("memory", "all") and model.belief_mode == "persistent"):
        conditions.extend([
            ("reset_task", 0.0, seeds[0]),
            ("reset_candidate", 0.0, seeds[0]),
            ("reset_both", 0.0, seeds[0]),
        ])

    if suite in ("robustness", "all"):
        modes = [
            "demo_features",
            "demo_vectors",
        ]

        if model.compatibility_type == "factorized":
            modes.extend([
                "evidence_features",
                "evidence_vectors",
            ])

        for mode in modes:
            for rate in rates:
                if rate == 0:
                    continue

                # Complete masking is deterministic and
                # does not require repeated random seeds.
                active_seeds = (
                    seeds[:1]
                    if rate == 1
                    else seeds
                )

                for seed in active_seeds:
                    conditions.append(
                        (mode, rate, seed)
                    )

    return conditions


def run_suite(
    checkpoint_path,
    device,
    output_path,
    suite,
    rates,
    seeds,
    batch_size,
):
    device = select_device(device)

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    snapshot = Path(
        checkpoint["config"]["data"]["snapshot_dir"]
    )

    manifest = json.loads(
        (snapshot / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    metadata = json.loads(
        (checkpoint_path.parent / "metadata.json")
        .read_text(encoding="utf-8")
    )

    if metadata["dataset_manifest"] != manifest:
        raise ValueError(
            "Dataset manifest differs from training snapshot"
        )

    dataset = ARCEpisodeDataset.from_snapshot(
        snapshot,
        "test",
    )

    if len(dataset) == 0:
        raise ValueError("Test dataset is empty")

    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    conditions = build_conditions(
        model,
        suite,
        rates,
        seeds,
    )

    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "objective": checkpoint["config"]["experiment"]["objective"],
        "encoder_type": model.encoder_type,
        "compatibility_type": model.compatibility_type,
        "evidence_mode": model.evidence_mode,
        "belief_mode": model.belief_mode,
        "test_sha256": manifest["splits"]["test"]["sha256"],
        "suite": suite,
        "batch_size": batch_size,
        "mask_rates": rates,
        "mask_seeds": seeds,
        "results": [],
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, (condition, rate, seed) in enumerate(
        conditions,
        start=1,
    ):
        result = evaluate_condition(
            model,
            loader,
            device,
            condition,
            rate,
            seed,
        )

        report["results"].append(result)

        accuracy = result["overall"]["program_accuracy"]

        kl = result["overall"]["belief_metrics"][
            "kl_divergence"
        ]["mean"]

        print(
            f"[{index}/{len(conditions)}] "
            f"{condition} | "
            f"mask={rate:.2f} | "
            f"seed={seed} | "
            f"acc={accuracy:.4f} | "
            f"KL={kl:.4f}",
            flush=True,
        )

        # Save after every condition so partial results
        # remain available if a later evaluation fails.
        temporary = output_path.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

        temporary.replace(output_path)

    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cuda",
    )

    parser.add_argument(
        "--suite",
        choices=(
            "clean",
            "memory",
            "robustness",
            "all",
        ),
        default="all",
    )

    parser.add_argument(
        "--rates",
        type=float,
        nargs="+",
        default=[0.1, 0.3, 0.5, 0.75, 1.0],
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if any(
        not 0 <= rate <= 1
        for rate in args.rates
    ):
        parser.error("Masking rates must be in [0, 1]")

    if args.batch_size <= 0:
        parser.error("Batch size must be positive")

    if args.output.exists():
        parser.error(
            "Output already exists; choose a new path"
        )

    run_suite(
        args.checkpoint,
        args.device,
        args.output,
        args.suite,
        args.rates,
        args.seeds,
        args.batch_size,
    )


if __name__ == "__main__":
    main()