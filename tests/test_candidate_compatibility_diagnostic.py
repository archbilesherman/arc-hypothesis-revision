"""Tests for the additive candidate-program compatibility experiment."""

import copy
import json

import pytest
import torch

from arc_revision.data.encoding import decode_hypotheses
from arc_revision.data.hypotheses import apply_hypothesis
from scripts.diagnostics.candidate_compatibility import (
    CompatibilityClassifier,
    evaluate_checkpoint,
    evaluate_loader,
    make_loader,
    make_splits,
    read_config,
    train,
    validate_config,
)


def tiny_config(tmp_path):
    config = read_config(
        __import__("pathlib").Path("configs/diagnostics/candidate_compatibility.yaml")
    )
    config["data"] = {
        "train_grids_per_family": 3,
        "validation_grids_per_family": 2,
        "test_grids_per_family": 2,
    }
    config["model"] = {"encoder_type": "joint", "embedding_dim": 16, "hidden_dim": 16}
    config["training"] = {
        "epochs": 1,
        "batch_size": 4,
        "learning_rate": 0.001,
        "device": "cpu",
    }
    config["output_dir"] = str(tmp_path / "diagnostic")
    return config


def test_balanced_pairs_and_disjoint_source_grids(tmp_path):
    splits = make_splits(tiny_config(tmp_path))
    all_grids = []
    for name, dataset in splits.items():
        pairs, ids, params, labels, family, kinds = dataset.tensors
        count = 3 if name == "train" else 2
        assert len(dataset) == 4 * count
        assert int(labels.sum()) == 2 * count
        assert (labels[::2] == 1).all()
        assert (labels[1::2] == 0).all()
        assert (family[::2] == family[1::2]).all()
        assert (kinds[::2] == kinds[1::2]).all()
        assert torch.equal(pairs[::2, 0], pairs[1::2, 0])
        assert torch.equal(ids[::2], ids[1::2])
        assert torch.equal(params[::2], params[1::2])
        assert (pairs[::2, 1] != pairs[1::2, 1]).flatten(1).any(dim=1).all()
        assert int((family == 0).sum()) == int((family == 1).sum())
        all_grids.extend(map(tuple, pairs[::2, 0].reshape(-1, 25).tolist()))
    assert len(all_grids) == len(set(all_grids))


def test_executable_consistency_labels(tmp_path):
    dataset = make_splits(tiny_config(tmp_path))["train"]
    pairs, ids, params, labels, _, _ = dataset.tensors
    for pair, op_ids, op_params, label in zip(pairs, ids, params, labels):
        candidate = decode_hypotheses(op_ids[None], op_params[None])[0]
        prediction = apply_hypothesis(pair[0], candidate)
        assert torch.equal(prediction, pair[1]) == bool(label.item())


def test_dataset_seed_reproducible(tmp_path):
    config = tiny_config(tmp_path)
    first, second = make_splits(config), make_splits(config)
    for name in first:
        for a, b in zip(first[name].tensors, second[name].tensors):
            assert torch.equal(a, b)


@pytest.mark.parametrize("encoder_type", ["joint", "shared"])
def test_backward_reaches_encoders_and_program_encoder(tmp_path, encoder_type):
    dataset = make_splits(tiny_config(tmp_path))["train"]
    pairs, ids, params, labels, _, _ = [tensor[:6] for tensor in dataset.tensors]
    model = CompatibilityClassifier(encoder_type, embedding_dim=16, hidden_dim=16)
    logits = model(pairs, ids, params)
    assert logits.shape == (6,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    for name, submodule in (
        ("demonstration", model.demonstration_encoder),
        ("program", model.program_encoder),
        ("head", model.compatibility_head),
    ):
        grads = [p.grad for p in submodule.parameters() if p.grad is not None]
        assert grads, f"No gradient reaches {name}"
        assert all(torch.isfinite(grad).all() for grad in grads)
        assert any(torch.any(grad != 0) for grad in grads)


def test_eval_breakdown_and_paired_ranking(tmp_path):
    dataset = make_splits(tiny_config(tmp_path))["validation"]
    model = CompatibilityClassifier("joint", embedding_dim=16, hidden_dim=16)
    metrics = evaluate_loader(model, make_loader(dataset, 3, False, 42), torch.device("cpu"))
    assert metrics["examples"] == 8
    assert metrics["positive_examples"] == 4
    assert metrics["negative_examples"] == 4
    assert set(metrics["by_family"]) == {"geometry", "geometry_color"}
    assert set(metrics["by_negative_kind"]) == {"geometry_conflict", "color_conflict"}
    for key in ("accuracy", "paired_ranking_accuracy", "positive_recall", "negative_specificity"):
        assert 0 <= metrics[key] <= 1


def test_one_epoch_smoke_train_and_evaluate(tmp_path):
    config = tiny_config(tmp_path)
    output = train(config)
    assert (output / "best.pt").is_file()
    assert (output / "last.pt").is_file()
    assert (output / "metadata.json").is_file()
    assert (output / "metrics.jsonl").is_file()
    report = evaluate_checkpoint(output / "best.pt", "cpu", output / "test_metrics.json")
    assert report["test"]["examples"] == 8
    assert report["encoder_type"] == "joint"
    assert report["chance_accuracy"] == 0.5
    assert json.loads((output / "test_metrics.json").read_text()) == report
    assert torch.load(output / "best.pt", weights_only=True)["config"] == config


def test_reject_mismatched_dataset_or_encoder_config(tmp_path):
    config = tiny_config(tmp_path)
    config["model"]["encoder_type"] = "unknown"
    with pytest.raises(ValueError, match="encoder_type"):
        validate_config(config)
    config = tiny_config(tmp_path)
    output = train(config)
    checkpoint = torch.load(output / "best.pt", weights_only=True)
    checkpoint["config"] = copy.deepcopy(checkpoint["config"])
    checkpoint["config"]["experiment"]["dataset_seed"] += 1
    mismatched = output / "mismatched.pt"
    torch.save(checkpoint, mismatched)
    with pytest.raises(ValueError, match="no longer matches"):
        evaluate_checkpoint(mismatched)
