"""Tests for controlled revision interventions."""

import pytest
import torch

from arc_revision.data.encoding import encode_hypotheses
from arc_revision.data.hypotheses import (
    Hypothesis,
    Operation,
)
from arc_revision.models.recurrent import (
    SequentialGRUHypothesisClassifier,
)

from scripts.diagnostics.revision_robustness import (
    mask_tensor,
)


def generator(seed=42):
    return torch.Generator(
        device="cpu"
    ).manual_seed(seed)


def test_zero_masking():
    x = torch.randn(2, 3, 128)

    result = mask_tensor(
        x,
        0.0,
        generator(),
    )

    assert torch.equal(x, result)


def test_complete_masking():
    x = torch.randn(2, 3, 128)

    result = mask_tensor(
        x,
        1.0,
        generator(),
    )

    assert not result.any()


def test_reproducible_masking():
    x = torch.ones(2, 3, 128)

    first = mask_tensor(
        x,
        0.5,
        generator(),
    )

    second = mask_tensor(
        x,
        0.5,
        generator(),
    )

    assert torch.equal(first, second)

    assert first.any()
    assert (first == 0).any()


def test_candidate_shared_mask():
    x = torch.ones(2, 3, 4, 64)

    result = mask_tensor(
        x,
        0.5,
        generator(),
    )

    for candidate in range(1, 4):
        assert torch.equal(
            result[:, :, 0],
            result[:, :, candidate],
        )


def test_whole_vector_masking():
    x = torch.ones(8, 5, 128)

    result = mask_tensor(
        x,
        0.5,
        generator(),
        whole_vector=True,
    )

    assert (
        (result.sum(dim=-1) == 0)
        | (result.sum(dim=-1) == 128)
    ).all()


@pytest.mark.parametrize(
    "encoder_type,compatibility_type",
    [
        ("shared", "none"),
        ("joint", "factorized"),
    ],
)
def test_memory_reset_independence(
    encoder_type,
    compatibility_type,
):
    torch.manual_seed(42)

    model = SequentialGRUHypothesisClassifier(
        encoder_type=encoder_type,
        compatibility_type=compatibility_type,
        scoring_head="candidate_gru",
    ).eval()

    encoded = encode_hypotheses((
        Hypothesis(),
        Hypothesis((
            Operation("rotate", (90,)),
        )),
        Hypothesis((
            Operation("replace_color", (1, 2)),
        )),
    ))

    demos = torch.randint(
        0, 10, (1, 3, 2, 5, 5)
    )

    cm = torch.ones(
        1, 3,
        dtype=torch.bool,
    )

    def forward(inputs):
        mask = torch.ones(
            1,
            inputs.shape[1],
            dtype=torch.bool,
        )

        return model(
            inputs,
            mask,
            encoded.op_ids[None],
            encoded.op_params[None],
            encoded.op_mask[None],
            encoded.param_mask[None],
            cm,
        )

    assert not model.reset_task_state
    assert not model.belief_head.reset_each_step

    with torch.inference_mode():
        original = forward(demos)

        model.reset_task_state = True
        model.belief_head.reset_each_step = True

        independent = forward(demos)

        # Every step should produce the same result
        # as evaluating that demonstration alone.
        for step in range(3):
            singleton = forward(
                demos[:, step:step + 1]
            )

            assert torch.allclose(
                independent[:, step],
                singleton[:, 0],
                atol=1e-5,
            )

        # Restore the original inference behavior.
        model.reset_task_state = False
        model.belief_head.reset_each_step = False

        restored = forward(demos)

        assert torch.allclose(
            original,
            restored,
            atol=1e-6,
        )


def test_nested_masking():
    """Higher masking rates remove a superset of features."""
    x = torch.ones(4, 5, 128)

    low = mask_tensor(
        x,
        0.1,
        generator(),
    )

    high = mask_tensor(
        x,
        0.5,
        generator(),
    )

    assert (
        (high == 0) | (low != 0)
    ).all()
