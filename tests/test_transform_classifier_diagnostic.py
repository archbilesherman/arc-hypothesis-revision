"""Tests for the isolated shared-vs-joint transformation encoder diagnostic."""

import copy
import json

import pytest
import torch

from scripts.diagnostics.transform_classifier import (
    NUM_CLASSES,
    TRANSFORM_NAMES,
    TransformClassifier,
    evaluate,
    make_base_grids,
    make_dataset,
    make_splits,
    train,
    transformations,
    validate_config,
)


def config(tmp_path, encoder="joint"):
    return {
        "experiment": {"name": "smoke", "seed": 42, "dataset_seed": 1234},
        "data": {"train_grids": 8, "validation_grids": 3, "test_grids": 3},
        "model": {"encoder_type": encoder, "embedding_dim": 16},
        "training": {"epochs": 1, "batch_size": 8, "learning_rate": 0.001, "device": "cpu"},
        "output_dir": str(tmp_path / encoder),
    }


def test_pairs_are_balanced_and_correct():
    grids = make_base_grids(4, seed=1)
    dataset = make_dataset(grids)
    assert len(dataset) == 4 * NUM_CLASSES
    assert TRANSFORM_NAMES == (
        "identity", "rotate_90", "rotate_180",
        "reflect_horizontal", "reflect_vertical",
    )
    labels = dataset.tensors[1]
    assert torch.bincount(labels, minlength=NUM_CLASSES).tolist() == [4] * 5
    pairs = dataset.tensors[0].reshape(4, 5, 2, 5, 5)
    torch.testing.assert_close(pairs[:, :, 0], grids[:, None].expand(-1, 5, -1, -1))
    torch.testing.assert_close(pairs[:, :, 1], transformations(grids))
    assert torch.equal(pairs[0, 1, 1], torch.rot90(grids[0], k=-1, dims=(0, 1)))
    assert torch.equal(pairs[0, 3, 1], torch.flip(grids[0], dims=(0,)))
    assert torch.equal(pairs[0, 4, 1], torch.flip(grids[0], dims=(1,)))


def test_splits_are_disjoint_by_input_grid(tmp_path):
    splits = make_splits(config(tmp_path))
    groups = []
    for name in ("train", "validation", "test"):
        dataset = splits[name]
        count = len(dataset) // NUM_CLASSES
        grids = dataset.tensors[0][::NUM_CLASSES, 0]
        assert len(grids) == count
        groups.append({tuple(x.flatten().tolist()) for x in grids})
    assert not (groups[0] & groups[1])
    assert not (groups[1] & groups[2])
    assert not (groups[0] & groups[2])


@pytest.mark.parametrize("encoder", ("joint", "shared"))
def test_classifier_shapes_and_gradients(encoder):
    model = TransformClassifier(encoder_type=encoder, embedding_dim=24)
    pairs = make_dataset(make_base_grids(2, seed=7)).tensors[0]
    logits = model(pairs)
    assert logits.shape == (10, 5)
    torch.nn.functional.cross_entropy(logits, torch.arange(5).repeat(2)).backward()
    grad = next(iter(model.encoder.parameters())).grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert not hasattr(model, "recurrent")
    assert not hasattr(model, "program_encoder")
    with pytest.raises(ValueError, match="shape"):
        model(pairs[:, 0])


@pytest.mark.parametrize("encoder", ("joint", "shared"))
def test_training_and_evaluation_round_trip(tmp_path, encoder):
    settings = config(tmp_path, encoder)
    output = train(settings)
    assert (output / "best.pt").is_file()
    assert (output / "last.pt").is_file()
    assert (output / "metrics.jsonl").is_file()
    rows = [json.loads(s) for s in (output / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["train"]["examples"] == 8 * NUM_CLASSES
    assert rows[0]["validation"]["examples"] == 3 * NUM_CLASSES
    report = evaluate(output / "best.pt", device_name="cpu", output=output / "test_metrics.json")
    assert report["test"]["examples"] == 3 * NUM_CLASSES
    assert report["encoder_type"] == encoder
    assert sum(sum(row) for row in report["confusion_matrix_rows_true_columns_predicted"]) == 3 * NUM_CLASSES
    assert report == json.loads((output / "test_metrics.json").read_text())


def test_bad_encoder_rejected(tmp_path):
    settings = copy.deepcopy(config(tmp_path))
    settings["model"]["encoder_type"] = "transformer"
    with pytest.raises(ValueError, match="encoder_type"):
        validate_config(settings)
