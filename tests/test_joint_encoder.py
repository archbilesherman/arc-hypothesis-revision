"""Joint CNN tests without changing existing shared-CNN coverage."""

import pytest
import torch

from arc_revision.data.dataset import ARCEpisodeDataset, collate_episodes
from arc_revision.data.generator import generate_episode
from arc_revision.models.encoder import JointCNNGridEncoder, SharedCNNGridEncoder
from arc_revision.models.recurrent import SequentialGRUHypothesisClassifier
from scripts.train import load_config, validate_config


@pytest.mark.parametrize("embedding_dim", [16, 128])
def test_joint_encoder_output_shape_and_padding(embedding_dim):
    torch.manual_seed(7)
    encoder = JointCNNGridEncoder(embedding_dim=embedding_dim).eval()
    demonstrations = torch.randint(0, 10, (2, 4, 2, 5, 5))
    demo_mask = torch.tensor([
        [True, True, False, False],
        [True, True, True, True],
    ])

    with torch.no_grad():
        output = encoder(demonstrations, demo_mask)

    assert output.shape == (2, 4, embedding_dim)
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[0, 2:]) == 0

    # Changing padded values, including out-of-range sentinels, must not matter.
    altered = demonstrations.clone()
    altered[~demo_mask] = -999
    with torch.no_grad():
        repeated = encoder(altered, demo_mask)
    torch.testing.assert_close(output, repeated)


def test_joint_encoder_is_sensitive_to_input_output_relationship():
    torch.manual_seed(10)
    encoder = JointCNNGridEncoder(embedding_dim=32).eval()
    demonstrations = torch.randint(0, 10, (1, 2, 2, 5, 5))
    altered = demonstrations.clone()
    altered[:, :, 1] = (altered[:, :, 1] + 1) % 10

    with torch.no_grad():
        a = encoder(demonstrations)
        b = encoder(altered)
    assert not torch.allclose(a, b)


def test_joint_encoder_gradient_reaches_first_and_last_layer():
    torch.manual_seed(11)
    encoder = JointCNNGridEncoder(embedding_dim=24)
    examples = torch.randint(0, 10, (2, 3, 2, 5, 5))
    loss = encoder(examples).square().mean()
    loss.backward()

    for p in (
        encoder.joint_encoder[0].weight,
        encoder.joint_encoder[-1].weight,
    ):
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert torch.any(p.grad != 0)


def test_joint_encoder_rejects_bad_inputs():
    encoder = JointCNNGridEncoder()
    good = torch.randint(0, 10, (1, 2, 2, 5, 5))

    with pytest.raises(ValueError, match="shape"):
        encoder(good[:, :, 0])
    with pytest.raises(TypeError, match="integer"):
        encoder(good.float())
    with pytest.raises(ValueError, match="range"):
        encoder(good.fill_(10))
    with pytest.raises(TypeError, match="boolean"):
        encoder(torch.zeros_like(good), torch.ones(1, 2, dtype=torch.int64))
    with pytest.raises(ValueError, match="shape"):
        encoder(torch.zeros_like(good), torch.ones(1, 3, dtype=torch.bool))


def test_default_remains_original_shared_encoder():
    implicit = SequentialGRUHypothesisClassifier(
        demonstration_dim=16, hidden_dim=16, program_dim=16
    )
    explicit = SequentialGRUHypothesisClassifier(
        demonstration_dim=16, hidden_dim=16, program_dim=16,
        encoder_type="shared",
    )
    assert isinstance(implicit.demonstration_encoder, SharedCNNGridEncoder)
    assert isinstance(explicit.demonstration_encoder, SharedCNNGridEncoder)
    # The full state dict from an old checkpoint still fits without translation.
    explicit.load_state_dict(implicit.state_dict(), strict=True)
    assert set(explicit.state_dict()) == set(implicit.state_dict())


def test_joint_encoder_selected_with_original_scoring_heads():
    for scoring_head in ("dot_product", "candidate_gru"):
        model = SequentialGRUHypothesisClassifier(
            demonstration_dim=16, hidden_dim=16, program_dim=16,
            scoring_head=scoring_head, encoder_type="joint",
        )
        assert isinstance(model.demonstration_encoder, JointCNNGridEncoder)
        assert model.encoder_type == "joint"

    with pytest.raises(ValueError, match="encoder_type"):
        SequentialGRUHypothesisClassifier(encoder_type="unknown")


def test_joint_encoder_full_model_forward_and_backward():
    dataset = ARCEpisodeDataset([
        generate_episode(seed=101, num_demos=2, ambiguous=True),
        generate_episode(seed=202, num_demos=5, ambiguous=True),
    ])
    batch = collate_episodes([dataset[0], dataset[1]])
    model = SequentialGRUHypothesisClassifier(
        demonstration_dim=16,
        hidden_dim=16,
        program_dim=16,
        scoring_head="candidate_gru",
        encoder_type="joint",
    )

    logits = model(
        batch.demonstrations,
        batch.demo_mask,
        batch.op_ids,
        batch.op_params,
        batch.op_mask,
        batch.param_mask,
        batch.candidate_mask,
    )
    assert logits.shape == (2, 5, 64)
    assert torch.isfinite(logits[1]).all()
    assert (logits[0, 2:] == 0).all()
    assert torch.isneginf(logits[0, :2, 8:]).all()

    final_steps = batch.demo_mask.sum(dim=1) - 1
    last = logits[torch.arange(2), final_steps]
    loss = torch.nn.functional.cross_entropy(last, batch.rule_index)
    loss.backward()
    assert model.demonstration_encoder.joint_encoder[0].weight.grad is not None
    assert model.belief_head.cell.weight_ih.grad is not None


def test_joint_configs_validate_and_legacy_configs_remain_shared():
    for name in ("baseline_joint", "revision_joint"):
        config = load_config(__import__("pathlib").Path(f"configs/{name}.yaml"))
        validate_config(config)
        assert config["model"]["encoder_type"] == "joint"
    for name in ("baseline", "revision"):
        config = load_config(__import__("pathlib").Path(f"configs/{name}.yaml"))
        validate_config(config)
        assert config["model"].get("encoder_type", "shared") == "shared"