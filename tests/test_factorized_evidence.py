"""Tests for factorized geometric and color evidence."""

import pytest
import torch

from arc_revision.data.encoding import encode_hypotheses
from arc_revision.data.hypotheses import (
    Hypothesis,
    Operation,
    apply_hypothesis,
)
from arc_revision.models.evidence import FactorizedEvidence
from arc_revision.models.compatibility import (
    FactorizedCompatibilityClassifier,
)
from arc_revision.models.recurrent import (
    SequentialGRUHypothesisClassifier,
)


HYPOTHESES = (
    Hypothesis(),
    Hypothesis((
        Operation("rotate", (90,)),
    )),
    Hypothesis((
        Operation("rotate", (90,)),
        Operation("replace_color", (1, 2)),
    )),
    Hypothesis((
        Operation("replace_color", (1, 2)),
        Operation("replace_color", (2, 3)),
    )),
    Hypothesis((
        Operation("reflect_horizontal"),
    )),
)


def make_inputs():
    torch.manual_seed(42)

    encoded = encode_hypotheses(HYPOTHESES)

    x = torch.arange(25).reshape(5, 5) % 10

    y = apply_hypothesis(
        x,
        HYPOTHESES[2],
    )

    demos = torch.stack(
        (x, y)
    )[None, None].repeat(1, 2, 1, 1, 1)

    dm = torch.tensor([[True, True]])

    cm = torch.ones(
        1,
        len(HYPOTHESES),
        dtype=torch.bool,
    )

    return demos, encoded, dm, cm


def forward_evidence(model, demos, encoded, dm, cm):
    return model(
        demonstrations=demos,
        programs=None,
        op_ids=encoded.op_ids[None],
        op_params=encoded.op_params[None],
        demo_mask=dm,
        candidate_mask=cm,
    )


def test_histogram_shape_and_count():
    model = FactorizedEvidence()

    demos, _, dm, _ = make_inputs()

    histograms = model.build_histograms(
        demos,
        dm,
    )

    assert histograms.shape == (
        1, 2, 8, 10, 10
    )

    assert (
        histograms.sum(dim=(-1, -2)) == 25
    ).all()


def test_color_correspondence():
    model = FactorizedEvidence()

    demos, _, dm, _ = make_inputs()

    histograms = model.build_histograms(
        demos,
        dm,
    )

    # Geometry ID 1 represents a 90-degree rotation.
    aligned = histograms[0, 0, 1]

    input_blue_count = (
        demos[0, 0, 0] == 1
    ).sum()

    # Every input blue cell becomes red.
    assert aligned[1, 2] == input_blue_count
    assert aligned[1, 1] == 0

    # Original red cells remain red.
    assert aligned[2, 2] == (
        demos[0, 0, 0] == 2
    ).sum()


def test_correct_geometry_consistency():
    model = FactorizedEvidence()

    demos, _, dm, _ = make_inputs()

    histograms = model.build_histograms(
        demos,
        dm,
    )

    stats = model.geometry_statistics(
        histograms
    )

    correct_geometry = stats[0, 0, 1]

    # Every source color has a deterministic mapping.
    assert correct_geometry[0] == 1

    # No same-input-color pair disagrees in output.
    assert correct_geometry[2] == 0

    # Color replacement merges existing red and blue.
    assert correct_geometry[1] < 1
    assert correct_geometry[3] > 0

    assert torch.isfinite(stats).all()


def test_geometry_ids():
    model = FactorizedEvidence()

    _, encoded, _, cm = make_inputs()

    ids = model.geometry_ids(
        encoded.op_ids[None],
        encoded.op_params[None],
        cm,
    )

    assert ids.tolist() == [
        [0, 1, 1, 0, 4]
    ]


def test_color_factorization():
    model = FactorizedEvidence().eval()

    _, encoded, _, cm = make_inputs()

    colors = model.encode_colors(
        encoded.op_ids[None],
        encoded.op_params[None],
        cm,
    )

    # Identity and pure rotation contain no color instructions.
    assert torch.allclose(
        colors[:, 0],
        colors[:, 1],
        atol=1e-6,
    )

    # Different geometric operations also contain no color instructions.
    assert torch.allclose(
        colors[:, 1],
        colors[:, 4],
        atol=1e-6,
    )

    # A color replacement must change the representation.
    assert not torch.allclose(
        colors[:, 1],
        colors[:, 2],
    )


def test_color_instruction_order():
    model = FactorizedEvidence().eval()

    hypotheses = (
        Hypothesis((
            Operation("rotate", (90,)),
            Operation("replace_color", (1, 2)),
            Operation("replace_color", (2, 3)),
        )),
        Hypothesis((
            Operation("replace_color", (1, 2)),
            Operation("replace_color", (2, 3)),
        )),
    )

    encoded = encode_hypotheses(hypotheses)

    cm = torch.ones(1, 2, dtype=torch.bool)

    colors = model.encode_colors(
        encoded.op_ids[None],
        encoded.op_params[None],
        cm,
    )

    # Removing geometry preserves the ordered color program.
    assert torch.allclose(
        colors[:, 0],
        colors[:, 1],
        atol=1e-6,
    )


def test_multiple_geometry_operations_rejected():
    model = FactorizedEvidence()

    encoded = encode_hypotheses((
        Hypothesis((
            Operation("rotate", (90,)),
            Operation("reflect_vertical"),
        )),
    ))

    cm = torch.ones(1, 1, dtype=torch.bool)

    with pytest.raises(ValueError, match="at most"):
        model.geometry_ids(
            encoded.op_ids[None],
            encoded.op_params[None],
            cm,
        )


def test_evidence_shape():
    model = FactorizedEvidence()

    demos, encoded, dm, cm = make_inputs()

    evidence = forward_evidence(
        model, demos, encoded, dm, cm
    )

    assert evidence.shape == (
        1, 2, len(HYPOTHESES), 64
    )

    assert torch.isfinite(evidence).all()


def test_padding():
    model = FactorizedEvidence()

    demos, encoded, dm, cm = make_inputs()

    dm[0, 1] = False
    cm[0, -1] = False

    evidence = forward_evidence(
        model, demos, encoded, dm, cm
    )

    assert not evidence[:, 1].any()
    assert not evidence[:, :, -1].any()


def test_temporal_independence():
    model = FactorizedEvidence().eval()

    demos, encoded, dm, cm = make_inputs()

    original = forward_evidence(
        model, demos, encoded, dm, cm
    )

    modified = demos.clone()
    modified[:, 1] = (modified[:, 1] + 1) % 10

    changed = forward_evidence(
        model, modified, encoded, dm, cm
    )

    assert torch.allclose(
        original[:, 0],
        changed[:, 0],
        atol=1e-6,
    )


def test_candidate_permutation():
    model = FactorizedEvidence().eval()

    demos, encoded, dm, cm = make_inputs()

    original = forward_evidence(
        model, demos, encoded, dm, cm
    )

    permutation = torch.tensor([4, 2, 0, 3, 1])

    permuted = model(
        demonstrations=demos,
        programs=None,
        op_ids=encoded.op_ids[None, permutation],
        op_params=encoded.op_params[None, permutation],
        demo_mask=dm,
        candidate_mask=cm[:, permutation],
    )

    assert torch.allclose(
        original[:, :, permutation],
        permuted,
        atol=1e-5,
    )


def test_gradients():
    model = FactorizedEvidence()

    demos, encoded, dm, cm = make_inputs()

    evidence = forward_evidence(
        model, demos, encoded, dm, cm
    )

    evidence.square().mean().backward()

    for module in (
        model.geometry_encoder,
        model.color_encoder,
        model.color_program_encoder,
        model.fusion,
    ):
        gradients = [
            parameter.grad
            for parameter in module.parameters()
            if parameter.grad is not None
        ]

        assert gradients

        assert all(
            torch.isfinite(grad).all()
            for grad in gradients
        )

        assert sum(
            grad.abs().sum().item()
            for grad in gradients
        ) > 0


def test_diagnostic_classifier():
    model = FactorizedCompatibilityClassifier()

    demos, encoded, _, _ = make_inputs()

    logits = model(
        demos[:, 0],
        encoded.op_ids[2:3],
        encoded.op_params[2:3],
    )

    assert logits.shape == (1,)
    assert torch.isfinite(logits).all()

    logits.square().mean().backward()

    assert model.classifier.weight.grad is not None


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="CUDA unavailable",
            ),
        ),
    ],
)
def test_model_integration(device):
    demos, encoded, dm, cm = make_inputs()

    model = SequentialGRUHypothesisClassifier(
        encoder_type="joint",
        scoring_head="candidate_gru",
        compatibility_type="factorized",
    ).to(device)

    logits = model(
        demos.to(device),
        dm.to(device),
        encoded.op_ids[None].to(device),
        encoded.op_params[None].to(device),
        encoded.op_mask[None].to(device),
        encoded.param_mask[None].to(device),
        cm.to(device),
    )

    assert logits.shape == (
        1, 2, len(HYPOTHESES)
    )

    assert torch.isfinite(logits).all()

    logits.square().mean().backward()

    if device == "cuda":
        torch.cuda.synchronize()

    assert (
        model.alternative_evidence
        .geometry_encoder[0].weight.grad
        is not None
    )

    assert (
        model.alternative_evidence
        .color_encoder[0].weight.grad
        is not None
    )