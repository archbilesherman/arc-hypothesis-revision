"""Tests for symbolic execution and compatibility evidence."""

import pytest
import torch

from arc_revision.data.encoding import encode_hypotheses
from arc_revision.data.hypotheses import (
    Hypothesis,
    Operation,
    apply_hypothesis,
)
from arc_revision.models.evidence import (
    SymbolicEvidence,
    execute_candidates,
    symbolic_version_space,
)
from arc_revision.models.recurrent import (
    SequentialGRUHypothesisClassifier,
)


HYPOTHESES = (
    Hypothesis(),
    Hypothesis((Operation("rotate", (90,)),)),
    Hypothesis((Operation("rotate", (180,)),)),
    Hypothesis((Operation("rotate", (270,)),)),
    Hypothesis((Operation("reflect_horizontal"),)),
    Hypothesis((Operation("reflect_vertical"),)),
    Hypothesis((Operation("reflect_main_diagonal"),)),
    Hypothesis((Operation("reflect_anti_diagonal"),)),
    Hypothesis((Operation("replace_color", (1, 2)),)),
    Hypothesis((Operation("swap_colors", (1, 2)),)),
    Hypothesis((
        Operation("permute_colors", tuple(reversed(range(10)))),
    )),
    Hypothesis((
        Operation("rotate", (90,)),
        Operation("replace_color", (1, 2)),
        Operation("replace_color", (2, 3)),
        Operation("reflect_vertical"),
    )),
)


def make_example():
    encoded = encode_hypotheses(HYPOTHESES)

    x = torch.arange(25).reshape(5, 5) % 10

    y = apply_hypothesis(
        x, HYPOTHESES[1]
    )

    demonstrations = torch.stack(
        (x, y)
    )[None, None].repeat(1, 2, 1, 1, 1)

    demo_mask = torch.tensor([[True, False]])

    candidate_mask = torch.ones(
        1, len(HYPOTHESES), dtype=torch.bool
    )

    return (
        demonstrations,
        encoded,
        demo_mask,
        candidate_mask,
    )


@pytest.mark.parametrize("index", range(len(HYPOTHESES)))
def test_execution_matches_reference(index):
    demos, encoded, dm, cm = make_example()

    predictions = execute_candidates(
        demos,
        encoded.op_ids[None],
        encoded.op_params[None],
        dm,
        cm,
    )

    expected = apply_hypothesis(
        demos[0, 0, 0],
        HYPOTHESES[index],
    )

    assert torch.equal(
        predictions[0, 0, index],
        expected,
    )


def test_symbolic_feature_shape():
    demos, encoded, dm, cm = make_example()

    features = SymbolicEvidence.features(
        demos,
        encoded.op_ids[None],
        encoded.op_params[None],
        dm,
        cm,
    )

    assert features.shape == (
        1, 2, len(HYPOTHESES), 23
    )

    assert torch.isfinite(features).all()
    assert (features >= 0).all()
    assert (features <= 1).all()


def test_exact_compatibility():
    demos, encoded, dm, cm = make_example()

    features = SymbolicEvidence.features(
        demos,
        encoded.op_ids[None],
        encoded.op_params[None],
        dm,
        cm,
    )

    # Rotation by 90 degrees generated the target.
    assert features[0, 0, 1, 0] == 1
    assert features[0, 0, 1, 1] == 1

    # Identity is inconsistent.
    assert features[0, 0, 0, 1] == 0


def test_padding():
    demos, encoded, dm, cm = make_example()

    cm[0, -1] = False

    features = SymbolicEvidence.features(
        demos,
        encoded.op_ids[None],
        encoded.op_params[None],
        dm,
        cm,
    )

    assert not features[:, 1].any()
    assert not features[:, :, -1].any()


def test_version_space_never_restores_candidates():
    demos, encoded, dm, cm = make_example()

    dm[:] = True

    demos[0, 1, 1] = demos[0, 1, 0]

    surviving = symbolic_version_space(
        demos,
        encoded.op_ids[None],
        encoded.op_params[None],
        dm,
        cm,
    )

    assert not (
        surviving[:, 1] & ~surviving[:, 0]
    ).any()


def test_symbolic_model_forward():
    demos, encoded, dm, cm = make_example()

    model = SequentialGRUHypothesisClassifier(
        encoder_type="joint",
        scoring_head="candidate_gru",
        compatibility_type="symbolic",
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

    assert logits.shape == (
        1, 2, len(HYPOTHESES)
    )

    assert torch.isfinite(logits).all()
    assert not logits[:, 1].any()

    logits[:, 0].sum().backward()

    assert any(
        parameter.grad is not None
        for parameter in model.alternative_evidence.parameters()
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_execution():
    demos, encoded, dm, cm = make_example()

    args = (
        demos,
        encoded.op_ids[None],
        encoded.op_params[None],
        dm,
        cm,
    )

    cpu = execute_candidates(*args)

    gpu = execute_candidates(
        *(tensor.cuda() for tensor in args)
    )

    assert torch.equal(cpu, gpu.cpu())