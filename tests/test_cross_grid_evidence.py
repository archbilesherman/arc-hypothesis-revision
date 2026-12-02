"""Tests for learned cross-grid correspondence evidence."""

import torch

from arc_revision.data.encoding import encode_hypotheses
from arc_revision.data.hypotheses import (
    Hypothesis,
    Operation,
)
from arc_revision.models.evidence import CrossGridEvidence
from arc_revision.models.recurrent import (
    SequentialGRUHypothesisClassifier,
)


def make_inputs():
    torch.manual_seed(42)

    demonstrations = torch.randint(
        0, 10, (2, 3, 2, 5, 5)
    )

    programs = torch.randn(2, 4, 128)

    demo_mask = torch.tensor([
        [True, True, True],
        [True, True, False],
    ])

    candidate_mask = torch.tensor([
        [True, True, True, True],
        [True, True, False, False],
    ])

    op_ids = torch.zeros(
        2, 4, 1,
        dtype=torch.long,
    )

    op_params = torch.zeros(
        2, 4, 1, 10,
        dtype=torch.long,
    )

    return (
        demonstrations,
        programs,
        op_ids,
        op_params,
        demo_mask,
        candidate_mask,
    )


def test_pair_feature_shape():
    model = CrossGridEvidence()

    demos, _, _, _, dm, _ = make_inputs()

    pairs = model.build_pairs(
        demos,
        dm,
    )

    assert pairs.shape == (2, 3, 625, 27)
    assert torch.isfinite(pairs).all()


def test_pair_feature_values():
    model = CrossGridEvidence()

    demos = torch.zeros(
        1, 1, 2, 5, 5,
        dtype=torch.long,
    )

    demos[0, 0, 0, 0, 0] = 2
    demos[0, 0, 1, 0, 0] = 3

    dm = torch.ones(
        1, 1,
        dtype=torch.bool,
    )

    pairs = model.build_pairs(demos, dm)

    first = pairs[0, 0, 0]

    # Input color is 2.
    assert first[2] == 1

    # Output color is 3.
    assert first[10 + 3] == 1

    # Both cells occupy the same coordinates.
    assert first[24] == 0
    assert first[25] == 0

    # Their colors differ.
    assert first[26] == 0


def test_evidence_shape():
    model = CrossGridEvidence()

    evidence = model(*make_inputs())

    assert evidence.shape == (2, 3, 4, 64)
    assert torch.isfinite(evidence).all()


def test_padding():
    model = CrossGridEvidence()

    evidence = model(*make_inputs())

    assert not evidence[1, 2].any()
    assert not evidence[1, :, 2:].any()


def test_gradients():
    model = CrossGridEvidence()

    args = list(make_inputs())

    args[1].requires_grad_(True)

    evidence = model(*args)

    loss = evidence.square().mean()
    loss.backward()

    assert args[1].grad is not None
    assert torch.isfinite(args[1].grad).all()
    assert args[1].grad.abs().sum() > 0

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    for layer in (
        model.query,
        model.key,
        model.value,
    ):
        assert layer.weight.grad.abs().sum() > 0


def test_candidate_permutation():
    model = CrossGridEvidence().eval()

    demos, programs, ids, params, dm, cm = (
        make_inputs()
    )

    original = model(
        demos, programs, ids, params, dm, cm
    )

    permutation = torch.tensor([2, 0, 3, 1])

    permuted = model(
        demos,
        programs[:, permutation],
        ids[:, permutation],
        params[:, permutation],
        dm,
        cm[:, permutation],
    )

    assert torch.allclose(
        original[:, :, permutation],
        permuted,
        atol=1e-5,
    )


def test_temporal_independence():
    model = CrossGridEvidence().eval()

    args = list(make_inputs())

    original = model(*args)

    modified = args[0].clone()

    # Change only the final demonstration.
    modified[:, 2] = (
        modified[:, 2] + 1
    ) % 10

    args[0] = modified

    changed = model(*args)

    assert torch.allclose(
        original[:, :2],
        changed[:, :2],
        atol=1e-6,
    )


def test_candidate_conditioning():
    model = CrossGridEvidence().eval()

    args = list(make_inputs())

    original = model(*args)

    programs = args[1].clone()
    programs[:, 0] += 2

    args[1] = programs

    changed = model(*args)

    assert not torch.allclose(
        original[:, :, 0],
        changed[:, :, 0],
    )

    assert torch.allclose(
        original[:, :, 1:],
        changed[:, :, 1:],
        atol=1e-5,
    )


def test_model_integration():
    hypotheses = (
        Hypothesis(),
        Hypothesis((
            Operation("rotate", (90,)),
        )),
        Hypothesis((
            Operation("replace_color", (1, 2)),
        )),
    )

    encoded = encode_hypotheses(hypotheses)

    demos = torch.randint(
        0, 10, (1, 2, 2, 5, 5)
    )

    dm = torch.ones(
        1, 2,
        dtype=torch.bool,
    )

    cm = torch.ones(
        1, 3,
        dtype=torch.bool,
    )

    model = SequentialGRUHypothesisClassifier(
        encoder_type="joint",
        scoring_head="candidate_gru",
        compatibility_type="cross_grid",
    )

    logits = model(
        demos,
        dm,
        encoded.op_ids[None],
        encoded.op_params[None],
        encoded.op_mask[None],
        encoded.param_mask[None],
        cm,
    )

    assert logits.shape == (1, 2, 3)
    assert torch.isfinite(logits).all()

    logits.square().mean().backward()

    assert (
        model.alternative_evidence.query.weight.grad
        is not None
    )