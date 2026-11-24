"""Relational attention functionality, regression, masking, and checkpoint tests."""

import pytest
import torch

from arc_revision.data.encoding import PARAM_CAPACITY, operation_masks
from arc_revision.models.compatibility import RelationalCompatibilityClassifier
from arc_revision.models.encoder import JointCNNGridEncoder, SharedCNNGridEncoder
from arc_revision.models.recurrent import SequentialGRUHypothesisClassifier
from arc_revision.models.relational import RelationalEvidenceEncoder


def _batch():
    torch.manual_seed(10)
    grids = torch.randint(0, 10, (2, 3, 2, 5, 5), dtype=torch.long)
    demos = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    # One rotate, one horizontal reflection, one identity; last is padded for row 0.
    ids = torch.tensor([[[1, 0], [2, 0], [0, 0]],
                        [[1, 0], [2, 0], [0, 0]]], dtype=torch.long)
    params = torch.zeros(2, 3, 2, PARAM_CAPACITY, dtype=torch.long)
    params[:, 0, 0, 0] = 1  # rotate 90
    op_mask, param_mask = operation_masks(ids)
    candidate_mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    return grids, demos, ids, params, op_mask, param_mask, candidate_mask


def _model():
    return SequentialGRUHypothesisClassifier(
        demonstration_dim=24, hidden_dim=24, program_dim=24,
        scoring_head="candidate_gru", encoder_type="joint",
        compatibility_type="relational_attention", relational_dim=16,
        attention_dim=32, attention_heads=4,
    )


def test_joint_global_output_and_checkpoint_keys_preserved():
    encoder = JointCNNGridEncoder(embedding_dim=24).eval()
    grids, mask, *_ = _batch()
    with torch.no_grad():
        global_only = encoder(grids, mask)
        global_with_spatial, spatial = encoder.forward_with_spatial(grids, mask)
        torch.testing.assert_close(global_only, global_with_spatial)
        assert spatial.shape == (2, 3, 64, 5, 5)
        assert (spatial[0, 2] == 0).all()
        legacy_j = encoder.joint_encoder
        inp = grids.clone().masked_fill(~mask[:, :, None, None, None], 0)
        onehot = torch.nn.functional.one_hot(inp.reshape(6, 2, 5, 5), 10)
        channels = onehot.permute(0, 1, 4, 2, 3).reshape(6, 20, 5, 5).float()
        expected = legacy_j(channels).reshape(2, 3, -1)
        expected = expected.masked_fill(~mask[:, :, None], 0)
        torch.testing.assert_close(global_only, expected)
    assert set(encoder.state_dict()) == {f"joint_encoder.{key}" for key in encoder.joint_encoder.state_dict()}


def test_masked_grid_sentinels_cannot_affect_valid_or_spatial_features():
    encoder = JointCNNGridEncoder(embedding_dim=24).eval()
    grids, mask, *_ = _batch()
    altered = grids.clone()
    altered[~mask] = -999
    with torch.no_grad():
        a = encoder.forward_with_spatial(grids, mask)
        b = encoder.forward_with_spatial(altered, mask)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)
        assert (x[0, 2] == 0).all()


def test_relational_candidate_logits_and_all_padding_are_correct():
    model = _model().eval()
    args = _batch()
    with torch.no_grad():
        logits = model(*args)
    assert logits.shape == (2, 3, 3)
    assert torch.isfinite(logits[args[1][:, :, None] & args[6][:, None, :]]).all()
    assert torch.isneginf(logits[0, :2, 2]).all()
    assert (logits[0, 2] == 0).all()


def test_candidate_permutation_is_equivariant():
    model = _model().eval()
    grids, demos, ids, params, opmask, pmask, cmask = _batch()
    perm = torch.tensor([1, 2, 0])
    with torch.no_grad():
        first = model(grids, demos, ids, params, opmask, pmask, cmask)
        second = model(grids, demos, ids[:, perm], params[:, perm],
                       opmask[:, perm], pmask[:, perm], cmask[:, perm])
    torch.testing.assert_close(second, first[:, :, perm], rtol=1e-5, atol=1e-5)


def test_gradient_reaches_joint_spatial_query_and_program():
    model = _model().train()
    grids, demos, ids, params, opmask, pmask, cmask = _batch()
    logits = model(grids, demos, ids, params, opmask, pmask, cmask)
    loss = logits[demos[:, :, None] & cmask[:, None, :]].square().mean()
    loss.backward()
    for tensor in (
        model.demonstration_encoder.joint_encoder[0].weight,
        model.relational_evidence.key.weight,
        model.relational_evidence.value.weight,
        model.relational_evidence.query.weight,
        model.program_encoder.operation_embedding.weight,
        model.belief_head.cell.weight_ih,
    ):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0


def test_future_demonstrations_cannot_change_earlier_scores():
    model = _model().eval()
    grids, demos, ids, params, opmask, pmask, cmask = _batch()
    changed = grids.clone()
    changed[1, 2] = (changed[1, 2] + 1) % 10
    with torch.no_grad():
        before = model(grids, demos, ids, params, opmask, pmask, cmask)
        after = model(changed, demos, ids, params, opmask, pmask, cmask)
    torch.testing.assert_close(before[1, :2], after[1, :2])


@pytest.mark.parametrize('encoder,scoring', [
    ('shared','dot_product'), ('shared','candidate_gru'),
    ('joint','dot_product'), ('joint','candidate_gru'),
])
def test_legacy_checkpoint_strict_reload(encoder, scoring):
    options = dict(demonstration_dim=16, hidden_dim=16, program_dim=16,
                   scoring_head=scoring, encoder_type=encoder)
    legacy = SequentialGRUHypothesisClassifier(**options)
    new_default = SequentialGRUHypothesisClassifier(**options, compatibility_type='none')
    new_default.load_state_dict(legacy.state_dict(), strict=True)
    assert not any(key.startswith('relational_evidence.') for key in legacy.state_dict())
    if encoder == 'shared':
        assert isinstance(legacy.demonstration_encoder, SharedCNNGridEncoder)


def test_invalid_configurations_are_rejected():
    with pytest.raises(ValueError, match='requires'):
        SequentialGRUHypothesisClassifier(
            encoder_type='shared', scoring_head='candidate_gru',
            compatibility_type='relational_attention'
        )
    with pytest.raises(ValueError, match='requires'):
        SequentialGRUHypothesisClassifier(
            encoder_type='joint', scoring_head='dot_product',
            compatibility_type='relational_attention'
        )
    with pytest.raises(ValueError, match='divisible'):
        RelationalEvidenceEncoder(64, 24, 24, attention_dim=30, num_heads=4)


def test_standalone_compatibility_forward_and_gradients():
    torch.manual_seed(3)
    model = RelationalCompatibilityClassifier(
        embedding_dim=24, hidden_dim=24, relational_dim=16,
        attention_dim=32, attention_heads=4,
    )
    grids, _, ids, params, *_ = _batch()
    logits = model(grids[:, 0], ids[:, 0], params[:, 0])
    assert logits.shape == (2,)
    logits.square().mean().backward()
    assert model.relational_evidence.query.weight.grad is not None
    assert model.program_encoder.operation_embedding.weight.grad is not None
