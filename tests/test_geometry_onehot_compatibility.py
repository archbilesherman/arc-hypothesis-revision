"""Controlled geometry-only one-hot vs learned program representation tests."""
import copy
import json
from pathlib import Path

import pytest
import torch

from arc_revision.data.encoding import encode_hypotheses
from arc_revision.data.hypotheses import Hypothesis, Operation
from scripts.diagnostics.geometry_onehot_compatibility import (
    GeometryOneHotCompatibilityClassifier,
    build_model,
    evaluate_checkpoint,
    evaluate_loader,
    geometry_ids,
    make_geometry_splits,
    train,
    validate_config,
)
from scripts.diagnostics import candidate_compatibility as base


def tiny_config(tmp_path, representation="onehot"):
    c = base.read_config(Path("configs/diagnostics/geometry_onehot_compatibility.yaml"))
    c["data"] = {
        "train_grids_per_family": 4,
        "validation_grids_per_family": 3,
        "test_grids_per_family": 3,
    }
    c["model"] = {"encoder_type": "joint", "embedding_dim": 16, "hidden_dim": 16}
    c["training"] = {"epochs": 1, "batch_size": 4, "learning_rate": 0.001, "device": "cpu"}
    c["diagnostic"] = {"representation": representation}
    c["output_dir"] = str(tmp_path / representation)
    return c


def test_all_eight_geometry_codes_decode():
    hypotheses = (
        Hypothesis(),
        Hypothesis((Operation("rotate", (90,)),)),
        Hypothesis((Operation("rotate", (180,)),)),
        Hypothesis((Operation("rotate", (270,)),)),
        Hypothesis((Operation("reflect_horizontal"),)),
        Hypothesis((Operation("reflect_vertical"),)),
        Hypothesis((Operation("reflect_main_diagonal"),)),
        Hypothesis((Operation("reflect_anti_diagonal"),)),
    )
    encoded = encode_hypotheses(hypotheses)
    ids = torch.nn.functional.pad(encoded.op_ids, (0, 1))
    params = torch.nn.functional.pad(encoded.op_params, (0, 0, 0, 1))
    torch.testing.assert_close(geometry_ids(ids, params), torch.arange(8))


def test_reject_composite_program():
    hypothesis = Hypothesis((Operation("rotate", (90,)), Operation("replace_color", (1, 2))))
    encoded = encode_hypotheses((hypothesis,))
    with pytest.raises(ValueError, match="geometry-only"):
        geometry_ids(encoded.op_ids, encoded.op_params)


def test_geometry_splits_preserve_pairs_and_holdout(tmp_path):
    datasets = make_geometry_splits(tiny_config(tmp_path))
    all_inputs = []
    for name, ds in datasets.items():
        pairs, ids, params, labels, family, kinds = ds.tensors
        assert len(ds) == (8 if name == "train" else 6)
        assert (family == 0).all()
        assert (labels[::2] == 1).all() and (labels[1::2] == 0).all()
        assert torch.equal(pairs[::2, 0], pairs[1::2, 0])
        assert torch.equal(ids[::2], ids[1::2])
        assert torch.equal(params[::2], params[1::2])
        all_inputs.extend(map(tuple, pairs[::2, 0].reshape(-1, 25).tolist()))
    assert len(set(all_inputs)) == len(all_inputs)


def test_onehot_encoder_is_fixed_and_head_shape_same(tmp_path):
    config = tiny_config(tmp_path)
    onehot = build_model(config)
    config2 = tiny_config(tmp_path, "learned")
    learned = build_model(config2)
    assert isinstance(onehot, GeometryOneHotCompatibilityClassifier)
    assert not hasattr(onehot, "program_encoder")
    assert hasattr(learned, "program_encoder")
    assert onehot.compatibility_head[0].weight.shape == learned.compatibility_head[0].weight.shape
    assert not any(True for _ in onehot.program_norm.parameters())


def test_gradients_reach_joint_cnn_and_compatibility_head(tmp_path):
    ds = make_geometry_splits(tiny_config(tmp_path))["train"]
    pairs, ids, params, labels = (x[:4] for x in ds.tensors[:4])
    model = build_model(tiny_config(tmp_path))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(pairs, ids, params), labels)
    loss.backward()
    for module in (model.demonstration_encoder, model.compatibility_head):
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any((g != 0).any() for g in gradients)


def test_train_eval_both_conditions(tmp_path):
    outputs = []
    for representation in ("onehot", "learned"):
        config = tiny_config(tmp_path, representation)
        output = train(config)
        assert (output / "last.pt").exists() and (output / "best.pt").exists()
        report = evaluate_checkpoint(output / "best.pt", device="cpu", output_path=output / "test_metrics.json")
        assert report["representation"] == representation
        assert report["test"]["examples"] == 6
        assert report["train"]["examples"] == 8
        assert report["test"]["positive_examples"] == 3
        assert 0 <= report["test"]["paired_ranking_accuracy"] <= 1
        assert "geometry_color" not in report["test"]
        assert json.loads((output / "test_metrics.json").read_text()) == report
        outputs.append(report)
    assert outputs[0]["split_sha256"] == outputs[1]["split_sha256"]


def test_reject_config_mismatch(tmp_path):
    c = tiny_config(tmp_path)
    c["model"]["encoder_type"] = "shared"
    with pytest.raises(ValueError, match="joint"):
        validate_config(c)
    c = tiny_config(tmp_path)
    c["diagnostic"]["representation"] = "wrong"
    with pytest.raises(ValueError, match="representation"):
        validate_config(c)


def test_seeded_datasets_reproduce(tmp_path):
    c = tiny_config(tmp_path)
    a, b = make_geometry_splits(c), make_geometry_splits(c)
    for key in a:
        for first, second in zip(a[key].tensors, b[key].tensors):
            assert torch.equal(first, second)
