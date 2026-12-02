"""Evaluate exact symbolic hypothesis filtering on held-out episodes."""

import argparse
import json
from pathlib import Path

import torch

from arc_revision.data.dataset import (
    ARCEpisodeDataset,
    make_dataloader,
)
from arc_revision.data.encoding import decode_hypotheses
from arc_revision.data.hypotheses import apply_hypothesis
from arc_revision.models.evidence import symbolic_version_space

from scripts.evaluate import (
    _new_stats,
    _add_result,
    _summarize,
    select_device,
)


@torch.inference_mode()
def evaluate(
    snapshot_dir: Path,
    device: str,
    batch_size: int = 32,
) -> dict:
    device = select_device(device)

    dataset = ARCEpisodeDataset.from_snapshot(
        snapshot_dir,
        "test",
    )

    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    overall = _new_stats()

    by_ambiguity = {
        "ambiguous": _new_stats(),
        "unambiguous": _new_stats(),
    }

    by_demos = {
        str(count): _new_stats()
        for count in range(2, 6)
    }

    unique_final = 0
    total = 0
    mask_disagreements = 0

    for batch in loader:
        gpu = batch.to(device)

        # Infer consistency from demonstrations and
        # executable candidates, not stored target labels.
        surviving = symbolic_version_space(
            gpu.demonstrations,
            gpu.op_ids,
            gpu.op_params,
            gpu.demo_mask,
            gpu.candidate_mask,
        )

        valid = (
            gpu.demo_mask[:, :, None]
            & gpu.candidate_mask[:, None, :]
        )

        # Compare inferred version spaces to ground truth
        # only after inference.
        mask_disagreements += int(
            (
                (surviving != gpu.valid_masks)
                & valid
            ).sum().item()
        )

        counts = surviving.sum(dim=-1)

        if (counts[gpu.demo_mask] == 0).any():
            raise RuntimeError(
                "Symbolic filtering eliminated every candidate"
            )

        # Uniform probability over surviving hypotheses.
        probabilities = (
            surviving.float()
            / counts.clamp_min(1).unsqueeze(-1)
        )

        masses = (
            probabilities * gpu.valid_masks
        ).sum(dim=-1).cpu()

        surviving = surviving.cpu()

        for row in range(batch.batch_size):
            num_demos = int(batch.num_demos[row])
            num_candidates = int(batch.num_candidates[row])

            final = surviving[row, num_demos - 1]

            unique_final += int(final.sum() == 1)
            total += 1

            # Deterministic first-survivor tie breaking.
            selected = int(final.long().argmax())

            hypothesis = decode_hypotheses(
                batch.op_ids[row, selected:selected + 1],
                batch.op_params[row, selected:selected + 1],
            )[0]

            predicted_grid = apply_hypothesis(
                batch.query_input[row],
                hypothesis,
            )

            program_ok = (
                selected == int(batch.rule_index[row])
            )

            grid_ok = torch.equal(
                predicted_grid,
                batch.query_output[row],
            )

            episode_masses = masses[
                row, :num_demos
            ].tolist()

            uniform_masses = [
                float(batch.valid_masks[row, step].sum())
                / num_candidates
                for step in range(num_demos)
            ]

            ambiguity = (
                "ambiguous"
                if batch.valid_masks[row, 0].sum() > 1
                else "unambiguous"
            )

            for stats in (
                overall,
                by_ambiguity[ambiguity],
                by_demos[str(num_demos)],
            ):
                _add_result(
                    stats,
                    program_ok,
                    grid_ok,
                    episode_masses,
                    uniform_masses,
                )

    if total == 0:
        raise RuntimeError("Test dataset is empty")

    manifest = json.loads(
        (snapshot_dir / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    return {
        "method": "exact_symbolic_filtering",
        "split": "test",
        "snapshot_dir": str(snapshot_dir),
        "test_sha256": manifest["splits"]["test"]["sha256"],
        "unique_final_fraction": unique_final / total,
        "version_space_disagreements": mask_disagreements,
        "metrics": {
            "overall": _summarize(overall),
            "by_ambiguity": {
                name: _summarize(stats)
                for name, stats in by_ambiguity.items()
            },
            "by_num_demos": {
                name: _summarize(stats)
                for name, stats in by_demos.items()
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--snapshot",
        type=Path,
        default=Path("data/generated/v1"),
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cuda",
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

    report = evaluate(
        args.snapshot,
        args.device,
        args.batch_size,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    if report["version_space_disagreements"] != 0:
        raise RuntimeError(
            "Symbolic version spaces disagree with ground truth"
        )


if __name__ == "__main__":
    main()