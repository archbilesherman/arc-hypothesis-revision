"""Tests for sequential belief-distribution metrics."""

import math

import pytest
import torch

from arc_revision.evaluation.metrics import belief_metrics


def calculate(probabilities, valid):
    probabilities = torch.tensor(
        probabilities,
        dtype=torch.float32,
    )[None]

    valid = torch.tensor(
        valid,
        dtype=torch.bool,
    )[None]

    targets = valid.float() / valid.sum(
        dim=-1,
        keepdim=True,
    )

    dm = torch.ones(
        1,
        probabilities.shape[1],
        dtype=torch.bool,
    )

    cm = torch.ones(
        1,
        probabilities.shape[2],
        dtype=torch.bool,
    )

    return belief_metrics(
        probabilities.clamp_min(1e-12).log(),
        targets,
        valid,
        dm,
        cm,
    )


def test_ideal_distribution():
    result = calculate(
        [[0.5, 0.5, 0.0, 0.0]],
        [[True, True, False, False]],
    )

    assert result["valid_space_mass"][0].item() == (
        pytest.approx(1.0)
    )

    assert result["kl_divergence"][0].item() == (
        pytest.approx(0.0, abs=1e-6)
    )

    assert result["belief_entropy"][0].item() == (
        pytest.approx(math.log(2))
    )


def test_premature_commitment():
    result = calculate(
        [[0.99, 0.01, 0.0, 0.0]],
        [[True, True, False, False]],
    )

    assert result["valid_space_mass"][0].item() == (
        pytest.approx(1.0)
    )

    assert result["kl_divergence"][0].item() > 1.0

    values, eligible = result[
        "premature_commitment_rate"
    ]

    assert eligible.item()
    assert values.item() == 1


def test_confidence_after_disambiguation():
    result = calculate(
        [[0.99, 0.01]],
        [[True, False]],
    )

    _, eligible = result[
        "premature_commitment_rate"
    ]

    assert not eligible.item()


def test_disconfirmation_recovery():
    result = calculate(
        [
            [0.70, 0.20, 0.10],
            [0.01, 0.98, 0.01],
        ],
        [
            [True, True, False],
            [False, True, False],
        ],
    )

    values, eligible = result[
        "disconfirmation_recovery_rate"
    ]

    assert not eligible[0, 0]
    assert eligible[0, 1]
    assert values[0, 1] == 1


def test_failed_recovery():
    result = calculate(
        [
            [0.70, 0.20, 0.10],
            [0.80, 0.10, 0.10],
        ],
        [
            [True, True, False],
            [False, True, False],
        ],
    )

    values, eligible = result[
        "disconfirmation_recovery_rate"
    ]

    assert eligible[0, 1]
    assert values[0, 1] == 0


def test_invalid_resurgence():
    result = calculate(
        [
            [0.49, 0.50, 0.01],
            [0.10, 0.50, 0.40],
        ],
        [
            [True, True, False],
            [False, True, False],
        ],
    )

    values, eligible = result[
        "invalid_resurgence_rate"
    ]

    assert eligible[0, 1]
    assert values[0, 1] == 1

    change, _ = result[
        "previously_invalid_mass_change"
    ]

    assert change[0, 1].item() == (
        pytest.approx(0.39)
    )


def test_padding_and_finite_metrics():
    logits = torch.tensor([
        [
            [0.0, 0.0, float("-inf")],
            [0.0, 0.0, 0.0],
        ]
    ])

    targets = torch.tensor([
        [
            [0.5, 0.5, 0.0],
            [0.0, 0.0, 0.0],
        ]
    ])

    valid = targets > 0

    dm = torch.tensor([
        [True, False]
    ])

    cm = torch.tensor([
        [True, True, False]
    ])

    result = belief_metrics(
        logits,
        targets,
        valid,
        dm,
        cm,
    )

    for values, eligible in result.values():
        assert torch.isfinite(values).all()
        assert not eligible[0, 1]